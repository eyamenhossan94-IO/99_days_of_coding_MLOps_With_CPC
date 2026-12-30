import unittest

from naive_bayes import MultinomialNaiveBayes


class NaiveBayesTests(unittest.TestCase):
    def test_classifies_tokenized_messages_with_unseen_words(self):
        docs = [
            ["free", "prize", "win", "now"],
            ["claim", "free", "bonus"],
            ["meeting", "agenda", "project", "update"],
            ["review", "pull", "request", "tests"],
        ]
        labels = ["spam", "spam", "work", "work"]
        nb = MultinomialNaiveBayes(alpha=1.0).fit(docs, labels)
        self.assertEqual(
            nb.predict([["win", "free", "voucher"], ["project", "tests", "tomorrow"]]),
            ["spam", "work"],
        )


if __name__ == "__main__":
    unittest.main()
