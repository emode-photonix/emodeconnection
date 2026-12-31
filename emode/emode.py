import atexit
import codecs
from datetime import datetime, timezone
from logging import getLogger
from logging.config import dictConfig
import os
from pathlib import Path
import platform
import secrets
import signal
from subprocess import DEVNULL, PIPE, Popen, TimeoutExpired
from threading import RLock, Thread
from typing import IO, Optional, Literal, Union
from .compat import (
    NDARRAY_REQUEST_SINCE,
    WARNINGS_SINCE,
    array_arguments,
    check_emode_version,
    parse_version,
    reads_ndarray,
    required_versions,
)
from .emodeclient import EModeClient
from .file_utils import Cache
from .plot import PlotImage
from .types import ArgumentError, EModeError, LicenseError
from .ui.account import is_login_required, sign_in

logger = getLogger(__name__)

# The EMode version a session has not asked for yet.
_NOT_ASKED = object()

# Arguments whose values never reach a log line.
_SECRET_ARGUMENTS = ("password",)


def _redacted(kwargs: dict) -> dict:
    """`kwargs` for a log line: a secret argument's value replaced."""
    return {k: ("<redacted>" if k in _SECRET_ARGUMENTS else v) for k, v in kwargs.items()}


def _forward_stdout(pipe: IO[bytes]) -> None:
    """Copy the solver's stdout into this process until the solver closes it.

    Reads chunks rather than lines, so a progress message the solver writes
    without a newline ("Solving modes...") shows up as soon as it is flushed,
    and decodes incrementally, so a multibyte character split across two
    chunks still comes out whole. print() is what IPython captures into the
    cell output.
    """
    fd = pipe.fileno()
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    try:
        while chunk := os.read(fd, 4096):
            print(decoder.decode(chunk), end="", flush=True)
        if tail := decoder.decode(b"", final=True):
            print(tail, end="", flush=True)
    finally:
        pipe.close()


def _port_file_label() -> str:
    """A name for this session's port file that no other launch draws.

    The solver publishes its port in a file named after this label, and the
    client reads that file. The launch time alone, to the microsecond, is not
    enough: clients that start together (parallel test workers, a pool of
    scripts) can draw the same time, share one file, and one of them then
    reads the other's port while the other waits for a file that is already
    gone. The process id and a random part make the name unique. The time
    stays first, so the files still sort by launch.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S%f")
    return f"{stamp}_{os.getpid()}_{secrets.token_hex(4)}"


def _launch_solver(cmd: list[str], ipython: bool, quiet: bool) -> "Popen[bytes]":
    """Start the solver with its stdout routed for this session.

    In a terminal the solver writes to the same stdout as this process. Under
    IPython its stdout is a pipe that `_forward_stdout` copies into the cell.
    A quiet session discards the solver's stdout in both cases. Its stderr is
    always inherited, so warnings and errors still show.
    """
    if quiet:
        return Popen(cmd, stdout=DEVNULL, stderr=None)
    if ipython:
        # unbuffered bytes here, decoded and printed by the forwarder
        return Popen(cmd, stdout=PIPE, stderr=None, bufsize=0)
    return Popen(cmd, stdout=None, stderr=None)


#: The calls that read the session and change nothing a plot shows (emodeconnection#182):
#: every other call counts a new generation, and a view fetched before it is fetched
#: again when the tab shows it. A function not listed counts, which at worst costs a fetch.
READ_ONLY_FUNCTIONS = frozenset(
    {
        "EM_session_info",
        "EM_component_details",
        "EM_version",
        "EM_material_explorer",
        "EM_monitor_field",
        "EM_warnings",
        "EM_logout",
        "EM_clear_session",
        # saved views are presets, kept beside the simulation: no plot shows them (emode#1703)
        "EM_saved_views",
        "EM_save_view",
        "EM_delete_saved_view",
    }
)
READ_ONLY_PREFIXES = ("EM_plot", "EM_get", "EM_login")


def changes_session(function: str) -> bool:
    """Whether a call of `function` can change what a plot of the session shows."""
    return function not in READ_ONLY_FUNCTIONS and not function.startswith(READ_ONLY_PREFIXES)


class EMode:
    def __init__(
        self,
        sim: Optional[str] = None,
        simulation_name: Optional[str] = "emode",
        license_type: Literal["2d", "3d", "default"] = "default",
        clear: Literal["none", "all", "latest", "oldest", "mine", "others"] = "none",
        save_path: Union[str, Path] = ".",
        verbose: bool = False,
        roaming: bool = False,
        open_existing: bool = False,
        new_name: Union[bool, str] = False,
        priority: Literal["pH", "pAN", "pBN", "pI", "pN"] = "pN",
        emode_cmd: Optional[list[str]] = None,
        force_open: bool = False,
        save: bool = True,
        quiet: bool = False,
    ):
        """
        Initialize defaults and create an EMode session.

        In a Jupyter or IPython session, what the solver prints (progress,
        reports) is forwarded into the notebook cell as it is produced.

        parameters:
        -----
        simulation_name: str
            The name of the default simulation to load.

        sim: str
            Alias for simulation_name.  simulation_name takes precedence.

        license_type: Literal['2d','3d','default'] = 'default'
            The type of license you wish to check out for this session.

        clear: Literal['none', 'all', 'latest', 'oldest', 'mine', 'others'] = 'none'
            Whether to clear old EMode sessions (thus kill previous sessions).
            Clearing is only supported for sessions launched from the same computer.
                'none': Do not clear any old sessions.
                'all': Clear all non-roaming sessions.
                'latest': Clear the latest non-roaming session.
                'oldest': Clear the oldest non-roaming session.
                'mine': Clear only sessions launched by the current user.
                'others': Clear sessions owned by the current user but launched by other users.

        save_path: str | Path = '.'
            The path to save results.

        verbose: bool = False
            Verbose output from EMode.

        roaming: bool = False
            Enable roaming mode

        open_existing: bool = False
            open an existing simulation.  If False, and <save_path>/<simulation_name>.eph
            exists, <save_path>/<simulation_name>_0.eph will be created.

        new_name: bool = False
            I'm not sure what this does?

        priority: Literal['pH', 'pAN', 'pN', 'pBN', 'pI'] = 'pN'
            The EMode process priority:
                'pH': High priority
                'pAN': Above Normal priority
                'pN': Normal priority
                'pBN': Below Normal priority
                'pI': Idle priority

        emode_cmd: Optional[list[str]] = None
            The command to use to invoke EMode as a command list.  This shouldn't need to be
            modified if you installed EMode normally.

        quiet: bool = False
            Hide everything EMode prints (progress, banners, reports). Warnings
            and errors still show.
        """
        self.setup_logging()

        if sim:
            logger.warning("The `sim` argument in the `EMode` class is depreciated, use `simulation_name` instead.")

        simulation_name = simulation_name or sim

        if not isinstance(simulation_name, str):
            raise TypeError("parameter 'simulation_name' must be a string")

        if not isinstance(save_path, (str, Path)):
            raise TypeError("parameter 'save_path' must be a string or pathlib.Path")

        if license_type not in ["2d", "3d", "default"]:
            raise ValueError(
                "parameter 'license_type' must be one of ['2d','3d','default']"
            )

        if clear not in ["none", "all", "latest", "oldest", "mine", "others"]:
            raise ValueError(
                "parameter 'clear' must be one of ['none', 'all', 'latest', 'oldest', 'mine', 'others']"
            )

        if priority not in ["pH", "pAN", "pN", "pBN", "pI"]:
            raise ValueError(
                "parameter 'priority' must be one of ['pH','pAN','pN','pBN','pI']"
            )

        self._dsim = simulation_name
        self._priority = priority
        self._verbose = verbose
        self._license_type = license_type
        self._clear = clear
        self._roaming = roaming
        self._ext = ".eph"
        self._port_file_label = _port_file_label()
        self._cache = Cache(self._port_file_label)
        self._save = save
        self.running = True
        self._in_flight = False
        self._emode_version_cache = _NOT_ASKED

        ipython = self.in_ipython()
        self._proc = _launch_solver(self.build_cmd_list(emode_cmd), ipython, quiet)
        if ipython and not quiet:
            # The solver's output reaches the cell through this process.
            self.setup_print_thread()
        self._client = EModeClient(self._cache, process=self._proc)
        atexit.register(self.close_atexit)
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        if hasattr(signal, "SIGHUP"):
            signal.signal(signal.SIGHUP, self._signal_handler)

        try:
            if open_existing:
                RV = self._first_call(
                    "EM_open", simulation_name=simulation_name, save_path=save_path, new_simulation_name=new_name, force=force_open
                )
            else:
                RV = self._first_call("EM_init", simulation_name=simulation_name, save_path=save_path)
        except ConnectionError:
            raise EModeError("EMode failed to launch.")
        except LicenseError as error:
            # EMode refused the session (no license available, a busy demo, a
            # demo that has ended, or no sign-in) and said why in its answer.
            if is_login_required(error) and self._client.connected:
                try:
                    self.call("EM_close", save=False)
                except (EModeError, ConnectionError, OSError):
                    pass
            self._shut_down_refused()
            raise

        self._dsim = RV[len("sim:") :]  # type: ignore
        from .ui.session import register_session

        register_session(self)

    def _first_call(self, function: str, **kwargs):
        """The call that starts the session, after a sign-in on the account page when EMode asks for one.

        EMode answers it with a ``LicenseError`` of code ``'login_required'``
        when no login is stored or the stored one is refused, and keeps the
        connection open. The account page then opens in the browser, and once
        EMode says the session is signed in the call is made again.
        """
        try:
            return self.call(function, **dict(kwargs))
        except LicenseError as error:
            if not is_login_required(error):
                raise
            sign_in(self, error)
        return self.call(function, **dict(kwargs))

    def _shut_down_refused(self) -> None:
        """Close the connection to a refused session and wait for EMode to exit."""
        self._client.close()
        self.running = False
        try:
            self._proc.wait(timeout=60)
        except TimeoutExpired:
            logger.warning("EMode did not exit after refusing the session")

    def build_cmd_list(self, emode_cmd):
        if platform.system() == "Windows":
            cmd = emode_cmd or ["EMode.exe"]
        else:
            cmd = emode_cmd or ["emode"]

        cmd += ["run", self._port_file_label]
        if self._license_type != "default":
            cmd += [f"-{self._license_type}"]
        if self._clear != "none":
            cmd += [f"-{self._clear}"]
        if self._verbose:
            cmd += ["-v"]
        if self._priority != "pN":
            cmd += [self._priority]
        if self._roaming:
            cmd += ["-r"]

        logger.info(f"emode command list: {cmd}")
        self._cmd = cmd
        return cmd

    def setup_logging(self):
        if log_level := os.getenv("EMODE_LOGGING", "WARNING"):
            dictConfig(
                {
                    "version": 1,
                    "disable_existing_loggers": False,
                    "formatters": {
                        "std": {
                            "format": "%(asctime)s.%(msecs)03d %(name)s %(levelname)s %(funcName)s %(message)s"
                        }
                    },
                    "handlers": {
                        "console": {
                            "class": "logging.StreamHandler",
                            "formatter": "std",
                            "level": log_level,
                        }
                    },
                    "loggers": {
                        "": {"handlers": ["console"], "level": log_level},
                        "matplotlib": {"level": "WARNING"},
                        "PIL": {"level": "WARNING"},
                    },
                }
            )

    def setup_print_thread(self):
        self._print_thread = Thread(
            name="print EMode output",
            target=_forward_stdout,
            args=(self._proc.stdout,),
            daemon=True,
        )
        self._print_thread.start()

    def in_ipython(self):
        try:
            _ = get_ipython()  # type: ignore
            self._ipython = True
        except NameError:
            self._ipython = False

        return self._ipython

    def _lock(self) -> RLock:
        """The lock every call holds, so the plot tab's thread and the script never interleave."""
        lock = self.__dict__.get("_call_lock")
        if lock is None:
            lock = self.__dict__.setdefault("_call_lock", RLock())
        return lock

    def call(self, function: str, **kwargs) -> Union[dict, Literal['failed'], float, str, list, PlotImage, None]:
        """Call `function` on EMode with `kwargs` and return its answer.

        Calls are serialized: the socket carries one request and its reply at
        a time, and the plot tab asks EMode for data from its own thread, so a
        call made while another is in flight waits for it.
        """
        with self._lock():
            try:
                return self._call(function, **kwargs)
            finally:
                if changes_session(function):
                    # a call that failed may have changed the session too
                    self.__dict__["_generation"] = self.generation + 1
                    server = self.__dict__.get("_ui")
                    if server is not None and server.running:
                        # the tab's workbench asks again what the session can plot (emode#1701)
                        server.publish("session-changed", {"generation": self.generation})

    @property
    def generation(self) -> int:
        """How many calls that can change the session this client has made (emodeconnection#182)."""
        return self.__dict__.get("_generation", 0)

    def _call(self, function: str, **kwargs) -> Union[dict, Literal['failed'], float, str, list, PlotImage, None]:
        logger.debug(f"calling '{function}' with args: {_redacted(kwargs)}")
        if not isinstance(function, str):
            raise TypeError("parameter 'function' must be of type 'str'")

        # An option an older EMode cannot read is refused here, before it is
        # sent: that EMode would refuse the whole message, not just the option.
        needs = required_versions(kwargs)
        if needs:
            info = self._emode_info()
            capabilities = set(info.get("views") or ()) if isinstance(info, dict) else set()
            check_emode_version(needs, self._emode_version(), function, capabilities)

        # An array goes as `__ndarray__` to an EMode that reads it, which keeps its
        # dtype and shape. An older EMode gets the list form, which cannot carry a
        # complex value, so that is refused here rather than failing in json.dumps.
        arrays = array_arguments(kwargs)
        ndarray_wire = False
        if arrays:
            ndarray_wire = reads_ndarray(self._emode_version())
            if not ndarray_wire:
                for argument, is_complex in arrays.items():
                    if is_complex:
                        raise ArgumentError(
                            f"A complex value needs EMode {NDARRAY_REQUEST_SINCE} or newer, "
                            "and this EMode is older. Update EMode, or send its real and "
                            "imaginary parts separately.",
                            function[3:] if function.startswith("EM_") else function,
                            argument,
                        )
        self._client.ndarray_wire = ndarray_wire

        sendset = kwargs
        sendset.update({"function": function})

        if "sim" not in sendset and "simulation_name" not in sendset:
            sendset["simulation_name"] = self._dsim

        self._client.send(sendset)
        self._in_flight = True

        try:
            rv = self._client.recv()
        except ConnectionError:
            logger.debug("connection closed by EMode, shutting down")
            self._client.close()
            self.running = False
            raise
        except OSError:
            # a read cut short leaves the reply in flight for close() to drain
            raise
        except Exception:
            # The reply arrived in full: an error reply, or one this client
            # could not decode. Nothing is left for close() to drain (#90).
            self._in_flight = False
            raise

        self._in_flight = False
        if isinstance(rv, PlotImage) and rv.png is not None and self.in_ipython():
            # A notebook draws the figure in the cell, as a matplotlib plot would.
            from IPython.display import display  # type: ignore

            display(rv)
            return None
        return rv

    def _emode_version(self) -> "str | None":
        """The version of the EMode this session talks to, asked once a session.

        None for an EMode older than 1.0.7, which has no ``version()`` and
        answers it with an error.
        """
        # Read through __dict__: a missing attribute would reach __getattr__,
        # which turns any name into an EMode call.
        version = self.__dict__.get("_emode_version_cache", _NOT_ASKED)
        if version is _NOT_ASKED:
            info = self._emode_info()
            version = info.get("emode") if isinstance(info, dict) else None
            self._emode_version_cache = version
        return version  # type: ignore[return-value]

    def _emode_info(self) -> "dict | None":
        """EMode's whole answer to ``version()``, asked once a session, None from an EMode older than 1.0.7.

        A session whose version was recorded without the answer (an older
        client's stand-in) is asked again.
        """
        info = self.__dict__.get("_emode_info_cache", _NOT_ASKED)
        if info is _NOT_ASKED:
            try:
                info = self.call("EM_version")
            except LicenseError:
                raise
            except EModeError:
                info = None
            if not isinstance(info, dict):
                info = None
            self._emode_info_cache = info
        return info  # type: ignore[return-value]

    @property
    def _views(self):
        """The session's plots, which the app tab lists."""
        views = self.__dict__.get("_view_registry")
        if views is None:
            from .ui.views import ViewRegistry

            views = self.__dict__.setdefault("_view_registry", ViewRegistry())
        return views

    def plot(self, result=None, /, block: bool = False, inline: "str | None" = None,
             file_name: "str | None" = None, file_type: str = "png", **kwargs):
        """Plot a field, the index, the shapes or the outline, in this session's browser tab.

        ``plot(result)`` plots a result this client holds instead, with no
        EMode call: a ``sweep()`` or ``chi2_spectrum()`` result (or the dict
        of a saved one), an ``OptimizationResult`` or a ``PulseResponse``, as
        ``result.plot()`` does, taking the same selection and figure options.

        Returns at once with a ``PlotHandle`` (its ``view`` holds the arrays shown,
        ``png()`` and ``save()`` draw a static image), after fetching the plot's
        data from EMode, so the tab loads it even when the script ends right
        after. The first ``plot()`` opens the tab and later ones update it.
        ``block=True`` waits until the tab is closed.

        Each plot is listed in the tab's sidebar as a saved view, named by its
        title, or by ``name`` (which replaces a saved view of that name), and
        EMode keeps it in the simulation file, so ``save()`` writes it and a
        file opened later lists it again (``saved_views()``). The same plot
        again is listed once. ``tags`` (a list of strings, or one string
        separated by commas) tags the saved view, and the tab's sidebar groups
        the saved views by their first tag. Replacing a saved view by name keeps
        its tags when ``tags`` is not given, and replaces them when it is
        (``tags=[]`` clears them). ``plot_S_matrix()``, ``material_explorer()``
        and the ``show()`` and ``plot()`` of a result take ``name`` and ``tags``
        too.

        With ``file_name`` the figure is saved under ``EM_figures/`` as
        ``file_type`` ('png', 'pdf' or 'svg'), and with ``EMODE_HEADLESS=1``, on
        Linux without a display, or with ``inline='png'`` in a notebook, the
        figure is drawn here and returned (or shown in the cell) as a
        ``PlotImage``.

        The arguments that change the data (``plane``, ``view``, ``component``,
        ``plot_function``, ``normalization``, ``mode``, ``port``, ``excitation``,
        ``profile``, ``wavelength``, ``slice_position``, ``z_position``,
        ``forward_only``, ``blend_slices``, ``resolution``, ``section``) go to
        EMode. ``z_position`` (um) is the z of the x-y cut, marked on a z-x or
        z-y panel of an EME device and taken by the x-y plane when
        ``slice_position`` is not given. The ones
        that change only the figure (``index_outline``, ``contours``,
        ``text_display``, ``mesh_display``, ``window_display``, ``legend``,
        ``title``, ``xlabel``, ``ylabel``, ``units``, ``font_size``,
        ``figure_size``, ``colorbar_label``, ``dpi``, ``colormap``,
        ``aspect_ratio``) stay in this client.

        The figure options: ``title``, ``xlabel`` and ``ylabel`` replace the
        panel's own text, ``colorbar_label`` names the colorbar, ``units``
        ('nm' or 'um', one for both axes or ``(x_unit, y_unit)``) rescales the
        coordinates, ``font_size`` is in points, ``figure_size`` is
        ``(width, height)`` in millimeters (80 by 56.6 by default) and ``dpi``
        is the resolution of a saved file (600 by default). An invalid
        ``units`` raises an ``ArgumentError`` naming it.

        ``view='gds'`` shows the GDS layers of the device's GDS sections, each
        layer and datatype placed where the layout puts it, with a layer panel
        in the tab. Its options stay in this client too: ``layers`` (by
        ``'layer/datatype'``, any of ``visible``, ``color``, ``opacity`` and
        ``hatch``, one of ``'/'``, ``'\\'``, ``'x'``, ``'-'``, ``'|'``, ``'+'``,
        ``'.'`` or ``''``), ``layer_properties`` (a KLayout ``.lyp`` file for a
        PDK's names, colors and hatches), ``shapes`` (True draws the
        simulation's shapes over the layers) and ``orientation`` (``'gds'``, the
        default, y up as KLayout draws the cell, or ``'layout'``, the layout
        view's axes with x increasing downward).

        An EMode older than 1.0.9 has no browser tab. It draws the plot in its
        own window (or returns a ``PlotImage`` headless), as it always has, and
        this client sends it only the arguments it takes, warning about the
        options it left out. ``plot_S_matrix()`` and ``material_explorer()`` do
        the same.
        """
        from .ui import session as ui

        if isinstance(result, bool):
            # plot(True), from before a result could be given: block
            result, block = None, result
        if result is not None:
            return ui.show_data(result, em=self, block=block, inline=inline, file_name=file_name,
                                file_type=file_type, **kwargs)
        return ui.plot(self, block=block, inline=inline, file_name=file_name, file_type=file_type, **kwargs)

    def browse(self) -> str:
        """Open this session's browser tab on the plot workbench, with no plot, and return its address.

        The workbench lists every piece of data the session holds, under Field
        (the device's field, each profile's modes, a free-space field, a
        monitor's plane, a far field ``farfield()`` computed, the schematic,
        the GDS layers) or Trend (the stored sweep, the pulse response, the
        operating point, the S-matrix, each profile's mode results, a profile
        set against wavelength, a convergence report, a material's index), and
        plots any of them with that data's own controls. It asks EMode for
        nothing until the tab shows it.
        """
        from .ui import session as ui

        return ui.browse(self)

    def saved_views(self) -> list:
        """The saved views of this session's plot tab: its simulation file's, then this session's.

        Each is a ``SavedView``, a recipe for a plot (its ``name``, ``kind``,
        ``arguments``, ``options`` and the ``tags`` the tab's Save sheet gave
        it), with ``show()`` to plot it again and
        ``delete()`` to remove it. A script's ``plot()`` saves one named by its
        title, or by ``name=``, and the workbench saves its state with Save or
        Save as. EMode keeps them in the simulation file, so ``save()`` writes
        them and a file opened later lists them again. Plots of data the
        script holds (a far field, a figure, a sweep's result) are listed in
        the tab for the session only and are not returned here.
        """
        from .ui import session as ui

        return ui.saved_views(self)

    def plot_S_matrix(self, input: "int | str" = 0, output: "int | str" = 1, plot_function: "str | None" = None,
                      block: bool = False, inline: "str | None" = None, file_name: "str | None" = None,
                      file_type: str = "png", **kwargs):
        """Plot one block of the solved S-matrix in this session's browser tab.

        The block from port `input` to port `output` (an index or a port's
        name), input modes along x and output modes along y, as
        `plot_function` ('abs^2', the default, 'angle', 'real' or 'imag').
        The tab's menus change the ports and the component without asking
        EMode, and its scale entries (``vmin`` and ``vmax`` here) fix the
        color scale. Returns a ``PlotHandle`` at once, or a ``PlotImage`` with
        ``file_name``, ``EMODE_HEADLESS=1`` or ``inline='png'``, as ``plot()``
        does, and takes the figure options of ``plot()`` (``title``,
        ``xlabel``, ``ylabel``, ``font_size``, ``figure_size`` (width and
        height in millimeters), ``colorbar_label``, ``dpi``, ``colormap``).
        """
        from .ui import session as ui

        return ui.plot_S_matrix(self, block=block, inline=inline, file_name=file_name, file_type=file_type,
                                input=input, output=output, plot_function=plot_function, **kwargs)

    def material_explorer(self, material: str = "SiO2", wavelengths: "tuple | None" = None,
                          step: "float | None" = None, x: "float | None" = None, component: str = "n_x",
                          block: bool = False, inline: "str | None" = None, file_name: "str | None" = None,
                          file_type: str = "png", **kwargs):
        """Plot a material's refractive index against wavelength in this session's browser tab.

        `material` is a name from EMode's material database, `wavelengths` a
        ``(min, max)`` range in nm (the model's own range by default), `step`
        the sampling in nm (1 nm by default), `x` the alloy fraction of a
        ternary (AlGaAs, InGaAs), and `component` 'n_x', 'n_y' or 'n_z'. The
        part of a range outside the model's is drawn dashed, extrapolated.
        Returns as ``plot()`` does, and takes its figure options (``title``,
        ``xlabel``, ``ylabel``, ``font_size``, ``figure_size`` in millimeters,
        ``dpi``).
        """
        from .ui import session as ui

        return ui.material_explorer(self, block=block, inline=inline, file_name=file_name,
                                    file_type=file_type, material=material, wavelengths=wavelengths,
                                    step=step, x=x, component=component, **kwargs)

    def close(self, **kwargs):
        logger.debug(f"closing connection with kwargs {kwargs}")
        try:
            kwargs.setdefault('save', self._save)
            if self._in_flight:
                # A call was interrupted mid-flight (e.g. by Ctrl-C): the server
                # answers it before it can see EM_close, so drain that reply first.
                try:
                    self._client.recv()
                except EModeError:
                    pass
                self._in_flight = False
            self.call("EM_close", **kwargs)
            self._client.close()
            self._proc.wait(timeout=60)

        except Exception:
            logger.exception("got exception closing client")

        self.running = False
        # every view holds its data, so the tab can still load what it has not
        # fetched yet once the solver is closed
        from .ui.session import exit_wait

        exit_wait(self)

    def warnings(self) -> list[str]:
        """The warnings EMode logged since this was last called, oldest first.

        Each is the text EMode also writes to the terminal. Reading them clears
        them, so calling this after a call returns that call's warnings. A
        program with no terminal (a notebook kernel, the MCP server, a test
        harness) reads the solver's warnings this way. An EMode older than
        1.0.9 keeps none, and this returns an empty list.
        """
        version = self._emode_version()
        if version is None or parse_version(version) < parse_version(WARNINGS_SINCE):
            return []
        return list(self.call("EM_warnings") or [])

    def __getattr__(self, name):
        def wrapper(*args, **kwargs):
            if args:
                kwargs["key"] = args[0]
                if len(args) > 1:
                    raise ValueError("Please pass all arguments as kwargs")
            return self.call("EM_" + name, **kwargs)

        return wrapper

    def _signal_handler(self, signum, frame):
        self.close_atexit()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    def close_atexit(self):
        if self._client.connected and self.running:
            self.close(save=self._save)
