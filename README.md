# Muon-induced isotope production in LEGEND-1000: FLUKA vs remage

Using the same geometry based on the cosmogenic setting of `legend-pygeom-l1000` and muon 
input from MUSUN, the isotope production was estimated in FLUKA and remage with the latter 
using several nuclear data libraries and hadronic physics list. 

## What you need

- [pixi](https://pixi.prefix.dev).  It reads `pixi.toml` and builds three environments.
- A FLUKA 4-5.1 binary to compile against. This requires a valid license.
- The MUSUN files, one per run, named `musun_output_<i>.dat`.
- A neutron data library for each campaign, unless the one that remage ships is enough.
  The ENDF libraries are built with
  [custom-g4ndl-generator](https://github.com/legend-exp/custom-g4ndl-generator), with the
  germanium cross section left unscaled.

The last three are either too large or require a license and have to be provided by the user.
`config.yaml` looks for them in `inp/`. `inp/l1000_cosmo.gdml` is in the repository, so the 
geometry can be rebuilt with nothing else.  It comes from `legend-pygeom-l1000 --detail cosmogenic`.

## Running it

Read `config.yaml` first: it holds the paths, the muon count, the number of runs, the
MUSUN intensity, the physics lists and the libraries.

    pixi run build-geom     # inp/ -> the simplified GDML and the FLUKA deck
    pixi run masses         # the mass of each target, from the GDML, for validation

    pixi run fluka-all      # the jobs, the campaign and the rates
    pixi run remage-all     # the macros, one campaign and its rates

One remage campaign is one physics list and one library, and it writes to its own folder:

    pixi run remage-run -- --physics-list QGSP_BIC_HP --library G4NDL-4.7

`pixi run geom-cost` reports what a deck costs FLUKA, if the geometry is changed.

## What comes out

`gen/production-<name>.json` holds, for each isotope, the number produced and the rate per
kilogram and year with its uncertainty.  The FLUKA file and the remage files have different
shapes, because FLUKA scores regions and remage scores tracks, but rates are normalized
in the same manner:
```
    production rate  = nuclei / exposure
    exposure  = n_muons / (muon_rate * seconds per year) * target mass
```
muon_rate is the MUSUN global intensity of the sampling box, and it is in `config.yaml`.

To differentiate the region in which the isotope was produced in, the output also contains 
`target` information specifying the volume.

## The geometry

FLUKA has no volume hierarchy, so every daughter has to be subtracted from its mother, and
FLUKA multiplies out the parentheses that this produces. FLUKA requires the number of terms 
to be below a specific number for the geometry definition to be valid: going over stops FLUKA 
after the last body, before the first region, and without a message.

`src/geom/` therefore does more than convert.  It drops the parts that are irrelevant for the 
study, wraps a daughter that needs several bodies in one body, groups the daughters that crowd 
one mother, and cuts each polycone into slabs while it is converted.  That last step is a patch
on the pyg4ometry converter rather than a change to the geometry, because a slab has to be
one zone holding one cone and one subtracted cone, and no Geant4 solid means that.
