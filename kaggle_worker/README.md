# Kaggle On-Demand Worker (`MeshCompute`)

1. Put your `kaggle.json` in `~/.kaggle/kaggle.json` (account must be **phone-verified** for Internet).
2. Edit `REPLACE_KAGGLE_USERNAME` in `kernel-metadata.json` and add `MESH_API_URL` + `MESH_API_TOKEN` under **Kaggle → Add-ons → Secrets** on that kernel.
3. Push & wake on demand:
   ```bash
   kaggle kernels push -p ./kaggle_worker/
   ```
   It drains all pending tasks from Cloudflare D1 and exits cleanly when the queue is empty.
