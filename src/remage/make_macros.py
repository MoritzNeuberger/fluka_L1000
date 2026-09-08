#!/usr/bin/env python3
"""Write one remage macro per hadronic physics list.

    pixi run remage-macros

The Track output scheme keeps a track only if its PDG code is on the filter list, so the
list holds every nuclide up to selenium at each of the ten excitation levels.  That gives
the same nuclei as an unfiltered run and takes one run from 8.9 GB to 58 MB.

The PDG code of a nucleus is 10LZZZAAAI.  The last digit is the excitation level, so a
metastable state has its own code and needs its own line.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load

HEADER = """# Isotope production in LEGEND-1000, with the geometry and the muons of the FLUKA study.
# make_macros.py writes this file.  Do not edit it by hand.

/RMG/Processes/HadronicPhysics {hadronic}
/RMG/Processes/LowEnergyEMPhysics Livermore
/RMG/Processes/DefaultProductionCut {cut} mm
/RMG/Processes/SensitiveProductionCut {cut} mm
/RMG/Geometry/IncludeGDMLFile {{geometry_file}}
/RMG/Output/ActivateOutputScheme Track

/run/initialize

/process/had/particle_hp/skip_missing_isotopes true
/process/had/particle_hp/do_not_adjust_final_state true

/RMG/Processes/Stepping/DaughterNucleusMaxLifetime {lifetime}
"""

FOOTER = """
/RMG/Output/FileName {output_file}
/RMG/Generator/Select MUSUNCosmicMuons
/RMG/Generator/MUSUNCosmicMuons/MUSUNFile {musun_file}

/run/beamOn {n_muons}
"""

if __name__ == "__main__":
    settings = load()
    physics, gen = settings["physics"], settings["paths"]["deck"].parent
    gen.mkdir(parents=True, exist_ok=True)
    filters = "\n".join(
        f"/RMG/Output/Track/AddParticleFilter {1000000000 + z * 10000 + a * 10 + level}"
        for z in range(1, physics["max_z"] + 1)
        for a in range(1, physics["max_a"] + 1)
        for level in range(physics["excitation_levels"])
    )
    for hadronic in physics["hadronic_lists"]:
        macro = gen / f"macro_{hadronic}.mac"
        macro.write_text(HEADER.format(hadronic=hadronic, cut=physics["production_cut_mm"],
                                       lifetime=physics["daughter_max_lifetime"]) + filters + FOOTER)
        print(f"wrote {macro.name}")
