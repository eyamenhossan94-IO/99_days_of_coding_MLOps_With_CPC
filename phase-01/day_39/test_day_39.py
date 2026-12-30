import unittest

from text_vectorizer import TfidfVectorizer


class TextVectorizerTests(unittest.TestCase):
    def test_tfidf_downweights_common_terms(self):
        docs = ["mlops pipeline run", "mlops model deploy", "mlops drift alert"]
        vec = TfidfVectorizer().fit(docs)
        matrix = vec.transform(["mlops deploy"])
        mlops_idx = vec.vocab_["mlops"]
        deploy_idx = vec.vocab_["deploy"]
        self.assertGreater(matrix[0][deploy_idx], matrix[0][mlops_idx])


if __name__ == "__main__":
    unittest.main()
