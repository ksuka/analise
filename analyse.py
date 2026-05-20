file_path = 'texts/petrov.txt'

import re
import matplotlib.pyplot as plt
from collections import Counter
from typing import List, Tuple, Optional
import os

class TextAnalyzer:
    
    def __init__(self, file_path: str, language: str = 'russian'):
        self.file_path = file_path
        self.language = language
        self.text = ""
        self.tokens = []
        
        self.stop_words = {
            'и', 'в', 'во', 'не', 'что', 'на', 'я', 'с', 'со', 'как', 'а', 
            'но', 'он', 'к', 'по', 'у', 'же', 'вы', 'за', 'из', 'о', 'об',
            'от', 'для', 'до', 'про', 'без', 'бы', 'его', 'ее', 'их', 'был',
            'была', 'было', 'были', 'это', 'эта', 'этот', 'эти', 'тот', 'та',
            'те', 'все', 'всех', 'всё', 'весь', 'этих', 'такой', 'так', 'также',
            'ещё', 'уже', 'вот', 'только', 'если', 'когда', 'чтобы', 'потому', 'или', 'она', 
            'мне', 'меня', 'еще', 'очень', 'сказал', 'сказала', 'быть', 'будет', 'который', 'которые', 
            'нас', 'него' 'ему', 'под', 'http', 'royallib', 'карл иваныч', 'карл',  'иваныч', 
            'наталья савишна', 'карла', 'иваныча', 'карлу', 'иванычу', 'матвеевич', 'ипполит', 'ипполиту', 
            'матвеевичу', 'ипполит', 'матвеевича', 'воробьянинов', 'остап', 'бендер', 'остап бендер', 'отец', 'федор',
            'tolstoy_lev', 'html', 'detstvo', 'author', 'спасибо', 'скачали', 'книгу', 'бесплатной', 'библиотеке', 'электронной',
            'нехлюдов', 'нехлюдова', 'павловна', 'марья', 'ильф', 'ильфа','петров', 'петрова',
            'александр иванович', 'лейтенант', 'лейтенанта', 'шмидт', 'шмидта', 'виктор', 'михайлович', 'отца', 
            'федора', 'елена', 'станиславовна', 'году', 'года', 'где', 'есть', 'они', 'ему', 'вам', 'вас', 'нет', 'даже', 'стал', 
            'там', 'сейчас', 'речь', 'идет', 'тут', 'имеется', 'виду', 'него', 'авторы', 'романа', 'кто', 'эрнест', 'павлович', 
            'клавдия', 'ивановна', 'паша', 'эмильевич', 'себе', 'себя', 

            'в', 'во', 'без', 'безо', 'близ', 'вместо', 'вне', 'для', 'до', 'за', 'из', 'изо',
            'из-за', 'из-под', 'к', 'ко', 'кроме', 'между', 'на', 'над', 'надо', 'о', 'об', 'обо',
            'от', 'ото', 'перед', 'передо', 'по', 'под', 'подо', 'при', 'про', 'ради', 'с', 'со',
            'сквозь', 'среди', 'у', 'через', 'ввиду', 'вследствие', 'наподобие', 'насчёт',
            'вроде', 'несмотря', 'спустя', 'благодаря', 'согласно', 'вопреки',

            'и', 'а', 'но', 'да', 'или', 'либо', 'то', 'же', 'однако', 'зато', 'чтобы', 'что',
            'чтоб', 'если', 'когда', 'пока', 'покуда', 'лишь', 'только', 'едва', 'чуть',
            'будто', 'как', 'словно', 'точно', 'чем', 'нежели', 'потому', 'так', 'также',
            'тоже', 'притом', 'причём', 'итак', 'следовательно', 'во-первых', 'во-вторых',
            'наконец', 'значит', 'сначала', 'затем', 'потом', 'после', 'прежде', 'теперь',


            'этот', 'эта', 'это', 'эти', 'этого', 'этой', 'этом', 'этих', 'этим', 'этими',
            'тот', 'та', 'то', 'те', 'того', 'той', 'том', 'тех', 'тем', 'теми',
            'такой', 'такая', 'такое', 'такие', 'такого', 'такой', 'таком', 'таких', 'таким', 'такими',
            'таков', 'такова', 'таково', 'таковы',
            'столько', 'столь',

            'во-первых', 'во-вторых', 'в-третьих', 'с одной стороны', 'с другой стороны',
            'таким образом', 'итак', 'следовательно', 'значит', 'значит', 'стало быть',
            'кстати', 'между прочим', 'наоборот', 'напротив', 'однако', 'тем не менее',
            'безусловно', 'разумеется', 'очевидно', 'вероятно', 'возможно', 'наверное',
            'говорят', 'кажется', 'по-моему', 'по-нашему', 'по-вашему', 'по мнению',
            'вообще говоря', 'строго говоря', 'честно говоря', 'мягко выражаясь',
            'к сожалению', 'к счастью', 'на беду', 'на радость', 'чего доброго',
            'словом', 'одним словом', 'короче говоря', 'лучше сказать'

        }
    
    def load_text(self) -> str:

        try:
            with open(self.file_path, 'r', encoding='windows-1251') as file:
                self.text = file.read()
            print(f"Загружен файл: {os.path.basename(self.file_path)}") # пишет только имя файла без пути
            print(f"Размер: {len(self.text)} символов")
            return self.text
        except Exception as e:
            print(f"Ошибка загрузки файла: {e}")
            return ""
    
    def preprocess(self, remove_stopwords: bool = True) -> List[str]:
        if not self.text:
            self.load_text()
        
        text_lower = self.text.lower()
        
        text_clean = re.sub(r'[^\w\s]', ' ', text_lower) #\w — буквы, цифры, подчеркивание, \s — пробелы, табуляция, переносы строк
        text_clean = re.sub(r'\d+', '', text_clean) #\d [0-9]
        
        tokens = text_clean.split()
        
        if remove_stopwords:
            tokens = [token for token in tokens 
                     if len(token) >= 3 and token not in self.stop_words]
        else:
            tokens = [token for token in tokens if len(token) >= 2]
        
        self.tokens = tokens
        print(f"Токенов после обработки: {len(tokens)}")
        return tokens
    


    def get_unigrams(self, top_n: int = 20) -> List[Tuple[str, int]]:
        
        unigram_counts = Counter(self.tokens)
        return unigram_counts.most_common(top_n)
    
    def get_bigrams(self, top_n: int = 20) -> List[Tuple[Tuple[str, str], int]]:
        
        bigrams = [(self.tokens[i], self.tokens[i+1]) 
                   for i in range(len(self.tokens) - 1)]
        bigram_counts = Counter(bigrams)
        return bigram_counts.most_common(top_n)
    
    def get_trigrams(self, top_n: int = 20) -> List[Tuple[Tuple[str, str, str], int]]:
        
        trigrams = [(self.tokens[i], self.tokens[i+1], self.tokens[i+2]) 
                    for i in range(len(self.tokens) - 2)]
        trigram_counts = Counter(trigrams)
        return trigram_counts.most_common(top_n)
    
    
    def visualize_unigrams(self, top_n: int = 20, save_path: Optional[str] = None):
        
        unigrams = self.get_unigrams(top_n)
        words = [word for word, _ in unigrams]
        counts = [count for _, count in unigrams]
        
        plt.rcParams['font.family'] = 'monospace'
        plt.figure(figsize=(12, 6))
        plt.bar(range(len(words)), counts, color='skyblue', edgecolor='black')
        plt.xlabel('Слова', fontsize=12)
        plt.ylabel('Частота', fontsize=12)
        plt.title(f'Топ-{top_n} самых частых слов в "{os.path.basename(self.file_path)}"', 
                  fontsize=12)
        plt.xticks(range(len(words)), words, rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


    
    def visualize_bigrams(self, top_n: int = 20, save_path: Optional[str] = None):
        
        bigrams = self.get_bigrams(top_n)
        bigram_texts = [f"{w1} {w2}" for (w1, w2), _ in bigrams]
        counts = [count for _, count in bigrams]
        
        plt.figure(figsize=(12, 6))
        plt.barh(range(len(bigram_texts)), counts, color='lightcoral', edgecolor='black')
        plt.xlabel('Частота', fontsize=12)
        plt.ylabel('Биграммы', fontsize=12)
        plt.title(f'Топ-{top_n} самых частых биграмм в "{os.path.basename(self.file_path)}"', 
                  fontsize=12)
        plt.yticks(range(len(bigram_texts)), bigram_texts)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


    def visualize_trigrams(self, top_n: int = 20, save_path: Optional[str] = None):
        
        trigrams = self.get_trigrams(top_n)
        trigram_texts = [f"{w1} {w2} {w3}" for (w1, w2, w3), _ in trigrams]
        counts = [count for _, count in trigrams]
        
        plt.figure(figsize=(12, 6))
        plt.barh(range(len(trigram_texts)), counts, color='lightcoral', edgecolor='black')
        plt.xlabel('Частота', fontsize=12)
        plt.ylabel('Триграммы', fontsize=12)
        plt.title(f'Топ-{top_n} самых частых триграмм в "{os.path.basename(self.file_path)}"', 
                  fontsize=12)
        plt.yticks(range(len(trigram_texts)), trigram_texts)
        plt.gca().invert_yaxis()
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


    
    def print_statistics(self):

        print("\n" + "-"*60)
        print(f"Статистика по: {os.path.basename(self.file_path)}")
        print("-"*60)
        
        
        print("\n Топ-10 униграмм:")
        unigrams = self.get_unigrams(10)
        for i, (word, count) in enumerate(unigrams, 1):
            print(f"  {i:2}. '{word}' - {count} раз")
        
        print("\n Топ-10 биграмм (пар слов):")
        bigrams = self.get_bigrams(10)
        for i, ((w1, w2), count) in enumerate(bigrams, 1):
            print(f"  {i:2}. '{w1} {w2}' - {count} раз")
        
        # Триграммы
        print("\n Топ-10 триграмм (троек слов):")
        trigrams = self.get_trigrams(10)
        for i, ((w1, w2, w3), count) in enumerate(trigrams, 1):
            print(f"  {i:2}. '{w1} {w2} {w3}' - {count} раз")
        
        print(f"\n Всего уникальных слов: {len(Counter(self.tokens))}")
        print(f" Всего токенов: {len(self.tokens)}")

def main():
    
    file_path = 'texts/petrov.txt'
    
    analyzer = TextAnalyzer(file_path, language='russian')
    
    analyzer.load_text()
    analyzer.preprocess(remove_stopwords=True)
    
    analyzer.print_statistics()
    
   
    analyzer.visualize_unigrams(top_n=20)
    analyzer.visualize_bigrams(top_n=20)
    analyzer.visualize_trigrams(top_n=20)

if __name__ == "__main__":
    main()