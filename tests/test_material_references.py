"""`MaterialReferences`, the sources of a material's property values, printed."""

from __future__ import annotations

from emode.types import MaterialReferences


def test_the_index_comes_first_with_its_range_and_every_property_is_named() -> None:
    refs = MaterialReferences(
        material='LN_MgO',
        wavelength_range=(500.0, 4000.0),
        references={
            'thermal_conductivity': 'Handbook\nNotes: at 300 K',
            'n': 'Gayer 2008',
            'some_new_property': 'Someone 2030',
        },
    )
    assert str(refs) == (
        'References for LN_MgO\n'
        '\n'
        'Refractive index (500 nm to 4000 nm)\n'
        '    Gayer 2008\n'
        '\n'
        'Thermal conductivity\n'
        '    Handbook\n'
        '    Notes: at 300 K\n'
        '\n'
        'some_new_property\n'
        '    Someone 2030\n'
        '\n'
        'Properties not listed take EMode\'s default values.'
    )


def test_an_index_without_a_range_has_none_printed() -> None:
    refs = MaterialReferences(material='user', wavelength_range=None, references={'n': 'User defined.'})
    assert 'Refractive index\n    User defined.' in str(refs)
