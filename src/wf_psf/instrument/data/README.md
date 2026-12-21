# Instrument response curves

## `euclid_vis_svo_public.csv`

Euclid VIS full response: transmission of the payload module (PLM) times
the quantum efficiency of the VIS detectors, for a photon counter. Used by
`wf_psf.instrument.sed_response` when `model_params.sed_response.source` is
`euclid_svo_public`, and as the fallback of `euclid_mdb` when the Euclid
Mission Database (MDB) tables are not found.

- Source: SVO Filter Profile Service, filter ID `Euclid/VIS.vis`
  (description "Euclid VIS (full response)", comment "Includes PLM (PayLoad
  Module) and detector QE"), retrieved on 2026-12-19 from
  <https://svo2.cab.inta-csic.es/theory/fps/index.php?id=Euclid/VIS.vis>.
- Profile reference given by SVO: Euclid MDB mission configuration SPV02,
  2018-06-16
  (<http://euclid.esac.esa.int/epdb/db/SPV02/SPV02/EUC_MDB_MISSIONCONFIGURATION-SPV02_2018-06-16T140000.00Z_01.01.xml.html>).
- Content: 551 rows, 436.9–986.6 nm in steps of 1 nm. The wavelengths were
  converted from Angstrom to nm; the transmission values are unchanged.
- Layout: comma-separated values with `#` header lines, the column names on
  the line before the `#units` line (the layout of the Euclid MDB CSV tables),
  read by `wf_psf.instrument.sed_response.read_response_table`.
- Only the shape of the curve matters to WaveDiff: the binned SED weights are
  normalised to sum to one.

SVO states no licence for its filter data. Its acknowledgement request is
reproduced below.

### Acknowledgement

> This research has made use of the SVO Filter Profile Service "Carlos
> Rodrigo", funded by MCIN/AEI/10.13039/501100011033/ through grant
> PID2023-146210NB-I00

### References

- Rodrigo, C., Cruz, P., Aguilar, J. F., et al. 2024, A&A, 689, A93
  (2024A&A...689A..93R).
- Rodrigo, C., Solano, E., Bayo, A. 2012, *The SVO Filter Profile Service*,
  IVOA Working Draft (2012ivoa.rept.1015R).
- Rodrigo, C., Solano, E. 2020, *The SVO Filter Profile Service*, XIV.0
  Scientific Meeting (virtual) of the Spanish Astronomical Society, 182
  (2020sea..confE.182R).
