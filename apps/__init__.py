"""
This package contains apps to better visualise our results:
 - analysis_app : web app for stage 1 alignment
 - recon_app    : web app for full TRACE reconstruction network
    - recon_app.recon_eeg_feature_adapter
                : extract stage 1 (alignment) portion from a full
                  TRACE network [the extracted checkpoint could be
                  used by analysis_app]
"""