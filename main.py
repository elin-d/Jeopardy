import json
import string
from nltk.tokenize import word_tokenize
from gensim.models.doc2vec import Doc2Vec, TaggedDocument

def preprocess(text):
    text = text.lower()
    tokens = word_tokenize(text)
    cleaned_tokens = []
    for token in tokens:
        if token not in string.punctuation:
            cleaned_tokens.append(token)
    return cleaned_tokens

questions = []
answers = []
corpus = []

with open('jeopardy.json', 'r', encoding='utf-8') as file:
    data = json.load(file)
    for item in data:
        question = item["question"]
        answer = item["answer"]
        tokens = preprocess(question)
        if tokens:
            questions.append(tokens)
            answers.append(answer)
            corpus.append(tokens)

tagged_corpus = [
    TaggedDocument(words=doc, tags=[str(i)])
    for i, doc in enumerate(questions)
]

model = Doc2Vec(vector_size=250, min_count=5, window=2, epochs=25, workers=4)
model.build_vocab(tagged_corpus)
model.train(tagged_corpus, total_examples=model.corpus_count, epochs=model.epochs)

print("Hello! I'm Tiger-Bot, a question answering bot who knows answers to all questions from the 'Jeopardy!' game.")
while True:
    print("Ask me something!")
    user_input = input()

    user_tokens = preprocess(user_input)

    print("Let's play!")

    user_vector = model.infer_vector(user_tokens)
    most_similar = model.dv.most_similar([user_vector], topn=1)[0]

    topic_number = int(most_similar[0])
    similarity = int(most_similar[1] * 100)

    print(f"I know this question: its number is {topic_number}. I'm {similarity}% sure of this.")
    print(answers[topic_number])

    print("Do you want to ask me again? (yes/no)")
    user_input = input()
    if user_input == "no":
        print("It was nice to play with you! Goodbye!")
        break
