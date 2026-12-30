"""HTTP entry point for the CapsuleYOLO Label Studio ML backend."""

import os

from label_studio_ml.api import init_app

from model import CapsuleYOLO


app = init_app(model_class=CapsuleYOLO)


if __name__ == "__main__":
    app.run(
        host=os.getenv("ML_BACKEND_HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "9090")),
    )
