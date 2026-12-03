"""Entry point GRATIS untuk Hugging Face Spaces (Gradio 6 + ZeroGPU).

Menjalankan Gradio secara native via `demo.launch()` (kompatibel 100% dengan ZeroGPU),
lalu memasang seluruh router FastAPI FedCaretex (`/health`, `/auth/*`, `/predict`,
`/predict/what-if`, `/fl/*`, `/audit/*`, `/history/*`, `/dataset/*`, dan `/api/v1/*`
Open Wearables) langsung ke instance FastAPI milik Gradio (`demo.app`).
"""

import threading
import gradio as gr

try:
    import spaces
    _gpu = spaces.GPU
except Exception:
    def _gpu(fn):
        return fn

from app.config import load_settings, validate_settings
from app.routers import audit, auth, dataset, fl, history, predict, wearables
from app.services.fl_service import get_coordinator


@_gpu
def _runtime_ping() -> str:
    c = get_coordinator()
    return (
        f"FedCaretex AI aktif | round={c.round} | ledger={c.ledger.kind} "
        f"| data={c.data_source} | env={c.s.app_env}"
    )


# Inisialisasi koordinator FL & validasi config sebelum menerima request
validate_settings(load_settings())
get_coordinator()

with gr.Blocks(title="FedCaretex AI — Unified Backend") as demo:
    gr.Markdown(
        """
        # FedCaretex AI — Unified Backend
        Server backend **FedCaretex** aktif 100% (AI + Open Wearables + Neon PostgreSQL + Audit Trail).

        - **Health Check:** `/health`
        - **Auth & OAuth:** `POST /auth/register`, `POST /auth/login`, `POST /auth/oauth`
        - **Prediksi & SHAP:** `POST /predict`, `POST /predict/what-if`
        - **Federated Learning:** `GET /fl/model`, `POST /fl/upload`, `POST /fl/aggregate`
        - **Open Wearables Terpadu:** `GET/POST /api/v1/users/{user_id}/summaries/daily`
        - **Blockchain Audit Trail:** `GET /audit/verify-chain`
        """
    )
    btn = gr.Button("Cek Status Backend")
    out = gr.Textbox(label="Status", interactive=False)
    btn.click(fn=_runtime_ping, outputs=out)


if __name__ == "__main__":
    # Luncurkan Gradio secara native (ZeroGPU-safe) dengan ssr_mode=False agar
    # FastAPI melayani langsung semua route GET/POST JSON tanpa proxy SvelteKit.
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        ssr_mode=False,
        prevent_thread_lock=True,
    )

    # Pasang seluruh router FastAPI FedCaretex di DEPAN catch-all route Gradio 6
    fastapi_app = demo.app
    before = len(fastapi_app.router.routes)
    fastapi_app.include_router(auth.router)
    fastapi_app.include_router(predict.router)
    fastapi_app.include_router(fl.router)
    fastapi_app.include_router(audit.router)
    fastapi_app.include_router(history.router)
    fastapi_app.include_router(dataset.router)
    fastapi_app.include_router(wearables.router)

    @fastapi_app.get("/health")
    def health():
        c = get_coordinator()
        return {
            "status": "ok",
            "service": "diabetes-risk-ai",
            "round_id": c.round,
            "ledger": c.ledger.kind,
            "env": c.s.app_env,
            "data_source": c.data_source,
        }

    new_routes = fastapi_app.router.routes[before:]
    fastapi_app.router.routes[:] = new_routes + fastapi_app.router.routes[:before]

    # Tahan proses utama tetap hidup
    threading.Event().wait()
