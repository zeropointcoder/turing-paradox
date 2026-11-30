# Knowledge Graph Generator

Builds a knowledge graph from text using an ML-based entity recogniser and co-occurrence statistics.


## Overview
- Preprocess text into words and basic features.

- Predict named entities using a `logistic regression` ML model trained on synthetic data.

- Count co-occurrences of entities in the same sentence to form weighted edges.

- Build and visualise a knowledge graph with weighted edges.

- Interactive interface allows text input and graph exploration.


## Run
```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

<!-- News-like text:
Apple and Microsoft announced a partnership to develop new software. 
The CEO of Apple, Tim Cook, visited London and Paris last week. 
Microsoft's headquarters are in Redmond, Washington. 
Investors from Goldman Sachs and JP Morgan showed interest in the collaboration.
-->

<!-- Historical / Educational:
Albert Einstein was born in Ulm, Germany. 
He studied at the Swiss Federal Institute of Technology in Zurich. 
Isaac Newton laid the foundations of classical mechanics in England. 
Marie Curie conducted pioneering research on radioactivity in Paris.
-->

<!-- Fiction / Story:
Harry Potter and Hermione Granger attended Hogwarts School of Witchcraft and Wizardry. 
Lord Voldemort threatened the wizarding world. 
Albus Dumbledore led the fight against evil forces. 
The story takes place in London and Hogsmeade.
-->

<!-- Technology / Business:
Tesla Motors, led by Elon Musk, launched the new Model S in California. 
Google announced updates to Android and Chrome at its San Francisco event. 
Amazon Web Services expanded in Ireland and Germany. 
IBM and Intel collaborate on artificial intelligence research.
-->