# AeroHydro 3D Engineering Studio

Universal 3D CAD, multiphysics airflow & conjugate heat transfer (CHT), **OpenFOAM 1912** RANS aerodynamics, and **1D Method-of-Characteristics (MOC)** hydraulic ram pump simulation software.

## Repository Structure

```text
├── backend/
│   ├── main.py              # FastAPI REST API + static UI server
│   ├── materials.py         # 18 built-in materials, auto-classification & custom JSON registry
│   ├── fluids.py            # Temperature-dependent fluid properties (Air, Water, Oil, Steam, Custom)
│   ├── geometry.py          # .glb/.gltf/.obj/.stl/.ply import, unit scaling, primitives & Numba voxelizer
│   ├── solver_cfd3d.py      # Numba-JIT 3D coupled Navier-Stokes + CHT + solar raycasting solver
│   ├── solver_openfoam.py   # OpenFOAM 1912 case generator & runner (blockMesh → snappyHexMesh → simpleFoam)
│   ├── solver_rampump.py    # 1D MOC transient water-hammer hydraulic ram pump solver
│   └── computations.py      # Engineering computation cards, part schedule & plain-text reports
├── frontend/
│   ├── index.html           # Studio UI (self-hosted Three.js, zero external CDNs)
│   ├── css/style.css        # Light/dark engineering CAD/CAE stylesheet
│   ├── js/                  # Viewport3D, MaterialsUI, RamPumpUI & main controller
│   └── vendor/three/        # Vendored Three.js r188 modules & loaders
├── data/samples/            # 5 bundled .glb 3D sample models
├── standalone/
│   ├── aerohydro_3d_studio.html     # Zero-backend editable WebGL1 3D studio (opens directly in browser)
│   └── fluid_simulation_studio.html # Earlier standalone CFD + hydraulic ram pump prototype
├── tests/
│   └── test_backend.py      # End-to-end pytest suite (materials, CAD upload, CFD, OpenFOAM, ram pump)
└── requirements.txt
```

## Quick Start

### Option 1: Zero-Backend Standalone HTML (Instant Browser Editing)
Open `standalone/aerohydro_3d_studio.html` directly in any modern browser to:
- Build, transform, rename, duplicate, or delete 3D parts and ports (`box`, `cylinder`, `pipe`, `solid`, `cutout`, `inlet`, `outlet`, `fan`, `heater`)
- Import `.glb`, embedded `.gltf`, `.obj` (+ `.mtl`), and binary/ASCII `.stl` models with unit scaling & `Y-Up`/`Z-Up` conversion
- Edit physical material properties or create custom materials (`localStorage`), run in-browser 3D CFD + CHT + solar raycasting, slice `X/Y/Z` planes, probe values, and run the 1D MOC Hydraulic Ram Pump Lab

### Option 2: Full Server Studio (Python + Numba JIT + OpenFOAM 1912)

1. **Install Python dependencies:**
   ```bash
   python3 -m pip install -r requirements.txt
   ```
2. **Optional — Install OpenFOAM 1912 (Ubuntu/Debian) for RANS `simpleFoam` + `openfoam_case.zip` exports:**
   ```bash
   sudo apt-get update && sudo apt-get install -y openfoam
   ```
   *(The solver automatically sets `WM_PROJECT_DIR=/usr/share/openfoam` and `FOAM_ETC=/usr/share/openfoam/etc` when present.)*
3. **Start the FastAPI server:**
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port 8000
   ```
   Open `http://localhost:8000` in your browser.

## Running Tests

```bash
PYTHONPATH=. pytest -v tests/test_backend.py
```

The test suite verifies health & sample auto-classification, `.obj`/`.stl` millimeter unit scaling, custom material persistence, tropical house solar roof material effects, Venturi internal water Bernoulli pressure drop, OpenFOAM 1912 end-to-end vehicle aerodynamics (`openfoam_case.zip`), and hydraulic ram pump mass conservation & cavitation detection.
