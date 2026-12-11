import random
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB


class Plugin:
    """Base class for ML plugins."""
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def execute(self, prompt: str) -> str:
        raise NotImplementedError("Plugin execute method must be implemented.")


class SyntheticSentimentPlugin(Plugin):
    """ML plugin: classifies sentiment using auto-generated sentences."""
    def __init__(self, name: str, description: str):
        super().__init__(name, description)
        self.texts, self.labels = self._generate_dataset()
        self.vectoriser = TfidfVectorizer()
        X = self.vectoriser.fit_transform(self.texts)
        self.model = MultinomialNB()
        self.model.fit(X, self.labels)

    def _generate_dataset(self):
        """Generate synthetic training sentences automatically."""
        positive_verbs = ["love", "enjoy", "like", "adore", "appreciate", "value"]
        negative_verbs = ["hate", "dislike", "detest", "loathe", "regret", "despise"]
        nouns = ["product", "service", "experience", "movie", "game", "app", "tool"]

        texts = []
        labels = []

        # generate 100 positive sentences
        for _ in range(100):
            verb = random.choice(positive_verbs)
            noun = random.choice(nouns)
            texts.append(f"I {verb} this {noun}")
            labels.append("positive")

        # generate 100 negative sentences
        for _ in range(100):
            verb = random.choice(negative_verbs)
            noun = random.choice(nouns)
            texts.append(f"I {verb} this {noun}")
            labels.append("negative")

        combined = list(zip(texts, labels))
        random.shuffle(combined)
        texts, labels = zip(*combined)
        return list(texts), list(labels)

    def execute(self, prompt: str) -> str:
        X_test = self.vectoriser.transform([prompt])
        prediction = self.model.predict(X_test)[0]
        return f"\n[SentimentPlugin] Predicted sentiment: {prediction}"


class SyntheticCategoryPlugin(Plugin):
    """ML plugin: classifies prompts into categories using auto-generated sentences."""
    def __init__(self, name: str, description: str):
        super().__init__(name, description)
        self.texts, self.labels = self._generate_dataset()
        self.vectoriser = TfidfVectorizer()
        X = self.vectoriser.fit_transform(self.texts)
        self.model = MultinomialNB()
        self.model.fit(X, self.labels)

    def _generate_dataset(self):
        """Generate synthetic sentences for Info, Warning, Error, Debug."""
        templates = {
            "Info": ["Here is some {noun}", "Information about {noun}", "Details of {noun}", "Learn about {noun}", "Check the {noun}"],
            "Warning": ["Caution: {noun}", "Be careful of {noun}", "Warning about {noun}", "Possible risk in {noun}", "Attention required: {noun}"],
            "Error": ["Error in {noun}", "Failed to execute {noun}", "Cannot process {noun}", "Critical failure with {noun}", "Exception occurred in {noun}"],
            "Debug": ["Debugging {noun}", "Check variable {noun}", "Trace log for {noun}", "Step-by-step {noun}", "Inspect {noun}"]
        }
        nouns = ["system", "file", "process", "operation", "connection", "task", "module", "function"]

        texts = []
        labels = []

        for label, tpls in templates.items():
            for _ in range(50):  # generate 50 synthetic sentences per category
                tpl = random.choice(tpls)
                noun = random.choice(nouns)
                texts.append(tpl.format(noun=noun))
                labels.append(label)

        combined = list(zip(texts, labels))
        random.shuffle(combined)
        texts, labels = zip(*combined)
        return list(texts), list(labels)

    def execute(self, prompt: str) -> str:
        X_test = self.vectoriser.transform([prompt])
        prediction = self.model.predict(X_test)[0]
        return f"\n[CategoryPlugin] Predicted category: {prediction}"


class PluginManager:
    """Manager to register and execute plugins."""
    def __init__(self):
        self.plugins = []

    def register_plugin(self, plugin: Plugin):
        self.plugins.append(plugin)

    def run_plugins(self, prompt: str):
        results = {}
        for plugin in self.plugins:
            results[plugin.name] = plugin.execute(prompt)
        return results


def main():
    manager = PluginManager()
    manager.register_plugin(SyntheticSentimentPlugin("sentiment", "Classifies text sentiment"))
    manager.register_plugin(SyntheticCategoryPlugin("category", "Classifies prompt category"))

    print("\nLLM ML Plugin Framework\n")
    prompt = input("Enter a prompt: ")
    outputs = manager.run_plugins(prompt)

    for plugin_name, result in outputs.items():
        print(f"\n{plugin_name}: {result}\n")


if __name__ == "__main__":
    main()
