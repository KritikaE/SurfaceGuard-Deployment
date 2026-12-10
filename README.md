# SurfaceGuard AI

Streamlit deployment. Keep the existing trained checkpoint `mit_b4_focus.pt` and `calibration.json` in this directory.

Use Python 3.11. Install Git LFS and track the checkpoint before committing it. Keep the course GitHub repository private. On Streamlit Community Cloud, choose the app.py path and Python 3.11 in advanced settings.

Local test:
```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Use a known 800 × 128 pixel industrial strip. CPU predictions may take time. No retraining is necessary.
