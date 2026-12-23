# PathDSP cinematic redesign

The prior intro used a small Streamlit iframe. Its theme toggle reset on a fresh session, and the response gauge used a single gradient. The redesign uses a viewport overlay, browser-local preferences and a four-part instrument backed by the actual prediction. The screen recording informed layout and contrast. The original Veo file supplies the intro. On portrait and unusually wide viewports the overlay fills the screen and the video preserves its full frame to protect the branding.

## What changed

- `app.py`, `pathdsp/intro.py`, `ui/intro/portal.js` and `portal.css` mount and dispose the cinematic overlay. The dashboard renders after Skip, playback completion, playback failure or reduced-motion bypass.
- `pathdsp/interface.py`, `ui/lab.css` and `ui/studio.html` implement the visual system, navigation and the five section scenes. The Overview offers a tilted illustrative DNA helix, a conceptual cell landscape, an Afatinib PubChem conformer, a descriptive cell-feature PCA atlas, and DGIdb associations. The atlas fits PCA over standardized catalogue features for visualization only. `scripts/prepare_scene_data.py` reproduces `ui/scene_data.json`.
- `pathdsp/lab_visuals.py`, `pathdsp/ic50.py` and `ui/ic50_gauge.html` display the prediction on a continuous drug-specific log concentration scale. The initial window is the same-drug GDSC fitting mean ±2 population SD. The scale expands for values outside it and flags an out-of-reference prediction. Drugs lacking a reference receive an adaptive log scale and an unavailable z-score. The distribution chart uses actual GDSC fitting measurements.
- `scripts/check_transformation_browser.py` verifies the browser behavior. Rollback archive `.local_backups/before-cinematic-redesign-20261106-135346.zip` preserves the prior implementation.

## Scientific and deployment boundaries

The model target is the supplied negative log10 IC50. Inverse conversion uses 10 raised to the negative target, with μM conditional on original assay metadata. The displayed z-score standardizes positive log10 IC50 against the same-drug GDSC fitting measurements. Color bands convey relative concentration position. Afatinib × ACH-000681 reproduces 13.77 μM and z = +0.704. The bundled response data lack an observed IC50 for that pair, and the mixed-source estimate is exploratory. Serving uncertainty intervals require independent calibration.

See [the transformation delivery record](TRANSFORMATION_DELIVERY.md) for the data audit, missing observations, checkpoint history, cross-source baseline, and separate held-out validation results. The prior Explainability import traceback occurred in a process holding the older inference module. Start a fresh server process after updating the source. The browser flags from the recording belong to the external Chrome launcher. The project uses localhost for development and requires HTTPS at the reverse proxy for a hosted deployment.

Run `.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8516` locally. Use Streamlit 1.65 or newer within the dependency range. Keep the bundled video, scene JSON, core data archive and model packages together. See [readiness and deployment instructions](READINESS.md) for the deployment checklist. Public hosting and a Docker build remain outside the verified local run.

## Visual comparison

The earlier light and dark captures are in `.local_training/transformation_browser/`. The new captures and browser evidence are in `.local_training/cinematic_v2/acceptance/`.
