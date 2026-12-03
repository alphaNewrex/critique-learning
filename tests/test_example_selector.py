import pandas as pd

from pipeline.pipeline import CritiquePipeline


class FakeRag:
    def search(self, prompt, k):
        self.requested = k
        return [(float(i), i) for i in range(k)]


def make_pipeline(selector=None, num_candidates=10):
    pipeline = CritiquePipeline(
        openai_api_key="unused", example_selector=selector, num_candidates=num_candidates
    )
    pipeline.rag = FakeRag()
    pipeline.train_df = pd.DataFrame({"prompt": [f"p{i}" for i in range(12)]})
    return pipeline


def test_without_a_selector_top_k_is_unchanged():
    pipeline = make_pipeline()
    rows = pipeline.get_example_rows({"prompt": "q"}, k=5)
    assert [r["prompt"] for r in rows] == ["p0", "p1", "p2", "p3", "p4"]
    assert pipeline.rag.requested == 5


def test_selector_chooses_from_the_full_candidate_list():
    def pick_last(row, candidates, k):
        return candidates[-k:]

    pipeline = make_pipeline(pick_last)
    rows = pipeline.get_example_rows({"prompt": "q"}, k=1)
    assert pipeline.rag.requested == 10
    assert [r["prompt"] for r in rows] == ["p9"]


def test_candidate_list_is_never_smaller_than_k():
    pipeline = make_pipeline(lambda row, candidates, k: candidates[:k], num_candidates=3)
    assert len(pipeline.get_example_rows({"prompt": "q"}, k=5)) == 5
