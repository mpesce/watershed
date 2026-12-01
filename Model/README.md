Model weights live here but are not committed (≈4.2 GB).

Run `scripts/fetch_model.sh --clean` from the repo root to download
`prism-ml/Bonsai-27B-mlx-1bit` from Hugging Face and write the text-only copy
to `Model/Bonsai-27B-1bit/` (vision tower removed). The Xcode project bundles
that folder into the app.

Bonsai-27B is Apache-2.0 licensed by PrismML; see `LICENSE.txt` and
`NOTICE.txt` inside the model folder.
