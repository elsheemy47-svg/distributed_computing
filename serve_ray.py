"""Phase 4: serve the model with Ray Serve. REPLICAS env var controls scaling."""
import os, time
import ray
from ray import serve
from starlette.requests import Request


@serve.deployment(num_replicas=int(os.environ.get("REPLICAS", 2)))
class SentimentModel:
    def __init__(self):
        import tensorflow as tf
        self.tf = tf
        self.model = tf.keras.models.load_model(os.environ.get("MODEL_PATH", "models/sentiment.keras"))

    @serve.batch(max_batch_size=32, batch_wait_timeout_s=0.01)
    async def predict_batch(self, texts: list):
        probs = self.model(self.tf.constant(texts), training=False).numpy().ravel()
        return [{"label": "positive" if p > 0.5 else "negative",
                 "confidence": float(p if p > 0.5 else 1 - p)} for p in probs]

    async def __call__(self, request: Request):
        if request.url.path.endswith("health"):
            return {"status": "ok"}
        body = await request.json()
        return await self.predict_batch(str(body["review"]))


if __name__ == "__main__":
    ray.init()
    serve.start(http_options={"host": "127.0.0.1", "port": 8000})
    serve.run(SentimentModel.bind(), route_prefix="/")
    print("Serving on http://127.0.0.1:8000")
    while True:
        time.sleep(3600)
