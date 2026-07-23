"""HTTP entry point for the CapsuleYOLO Label Studio ML backend."""

from label_studio_ml.api import init_app

from model import CapsuleYOLO


app = init_app(model_class=CapsuleYOLO)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9090)
