# Muon-induced isotope production in LEGEND-1000: FLUKA against remage

The same geometry and the same muons are given to FLUKA and to remage, and the isotope
production rates are compared.  The muons come from MUSUN, so the two codes see the same
primaries and the comparison is direct.

The remage side can be run with a different neutron data library or a different hadronic
physics list, one campaign per combination.

## Layout

    config.yaml   every path and every number that defines a run
    inp/          the raw geometry
    src/geom/     the simplified GDML, the FLUKA deck and the target masses
    src/fluka/    the jobs, the runs and the rates
    src/remage/   the macros, the runs and the rates
    src/report/   the plots
    gen/          everything the workflow writes; not in the repository

## What you need

- [pixi](https://pixi.prefix.dev).  It reads `pixi.toml` and builds three environments.
- A FLUKA 4-5.1 installation.  FLUKA is not a conda package.
- The MUSUN files, one per run, named `musun_output_<i>.dat`.
- A neutron data library for each campaign, unless the one that remage ships is enough.
  The ENDF libraries are built with
  [custom-g4ndl-generator](https://github.com/legend-exp/custom-g4ndl-generator), with the
  germanium cross section left unscaled.

Those three are too large for the repository, and `config.yaml` looks for them in `inp/`.
A symbolic link is enough:

    ln -s <the MUSUN folder>        inp/musun
    ln -s <the FLUKA installation>  inp/fluka
    mkdir inp/ndl && ln -s <a library> inp/ndl/G4NDL4.7

`inp/l1000_cosmo.gdml` is in the repository, so the geometry can be rebuilt with nothing
else.  It comes from `legend-pygeom-l1000 --detail cosmogenic`.

`gen/` does not exist in a fresh clone.  The tasks create it.  It ends up holding the
campaigns, which run to tens of gigabytes each, so point `fluka_jobs` and `remage_out`
at a scratch filesystem if `gen/` is not on one.

## Running it

Read `config.yaml` first: it holds the paths, the muon count, the number of runs, the
MUSUN intensity, the physics lists and the libraries.  Nothing else has to be edited.

    pixi run build-geom     # inp/ -> the simplified GDML and the FLUKA deck
    pixi run masses         # the mass of each target, from the GDML

    pixi run fluka-all      # the jobs, the campaign and the rates
    pixi run remage-all     # the macros, one campaign and its rates

One remage campaign is one physics list and one library, and it writes to its own folder:

    pixi run remage-run -- --physics-list QGSP_BIC_HP --library G4NDL-4.7

`pixi run geom-cost` reports what a deck costs FLUKA, if the geometry is changed.

## What comes out

`gen/production-<name>.json` holds, for each isotope, the number produced and the rate per
kilogram and year with its uncertainty.  The FLUKA file and the remage files have different
shapes, because FLUKA scores regions and remage scores tracks, but the rates mean the same
thing and are worked out the same way:

    rate [1 / (kg yr)] = nuclei / exposure
    exposure  [kg yr]  = n_muons / (FI * seconds per year) * target mass

FI is the MUSUN global intensity of the sampling box, and it is in `config.yaml`.

## Two things that are easy to get wrong

**A nucleus belongs to the target it was born in, not to its proton number.**  Copper makes
Cu, Zn and Ga, and steel and germanium both make P through Cl.  `src/geom/target_volumes.py`
finds the birth volume, which is what RESNUCLEI does by scoring one region at a time.

**A track is not a production.**  Elastic scattering and pair conversion leave a recoiling
target nucleus, and the remage track output records it like any other.  For Ge-77 and Ar-41
this changes nothing; Ge-76 keeps 3.8 % and Ar-40 keeps 1.5 %.  The processes that are
dropped are listed in `config.yaml`.

## The geometry

FLUKA has no volume hierarchy, so every daughter has to be subtracted from its mother, and
FLUKA multiplies out the parentheses that this produces.  The terms after that expansion,
not the number of zones, are what the run has to stay under: going over stops FLUKA after
the last body, before the first region, and without a message.

`src/geom/` therefore does more than convert.  It drops the parts that make no isotopes,
wraps a daughter that needs several bodies in one body, groups the daughters that crowd one
mother, and cuts each polycone into slabs while it is converted.  That last step is a patch
on the pyg4ometry converter rather than a change to the geometry, because a slab has to be
one zone holding one cone and one subtracted cone, and no Geant4 solid means that.

This part is taken from the study that this repository replaces.  It is unchanged except
for the 2-D cross product, which numpy 2 removed.  The deck it writes is byte identical to
the one the published campaigns were run with, and every material mass agrees exactly.
