import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
from analyse import TextAnalyzer
from typing import List, Dict, Tuple
import os

class MultiTextComparator:
    """Класс для сравнения двух авторов по нескольким их произведениям"""
    
    def __init__(self, author1_files: List[str], author2_files: List[str], 
                 author1_name: str, author2_name: str):
        """
        Инициализация с несколькими файлами для каждого автора
        
        Args:
            author1_files: список путей к файлам первого автора
            author2_files: список путей к файлам второго автора
            author1_name: имя первого автора
            author2_name: имя второго автора
        """
        self.author1_files = author1_files
        self.author2_files = author2_files
        self.author1_name = author1_name
        self.author2_name = author2_name
        
        # Для хранения объединенных токенов
        self.tokens1 = []
        self.tokens2 = []
        
        # Для хранения статистики по каждому файлу
        self.files_stats1 = []
        self.files_stats2 = []
    
    def load_and_merge_authors(self) -> Tuple[List[str], List[str]]:
        """
        Загрузка и объединение всех произведений каждого автора
        
        Returns:
            (tokens1, tokens2) - объединенные списки токенов для каждого автора
        """
        print(f"\n{'='*60}")
        print(f"ЗАГРУЗКА ПРОИЗВЕДЕНИЙ")
        print(f"{'='*60}")
        
        # Загружаем произведения первого автора
        print(f"\n📚 {self.author1_name}:")
        all_tokens1 = []
        for file_path in self.author1_files:
            analyzer = TextAnalyzer(file_path)
            analyzer.load_text()
            tokens = analyzer.preprocess(remove_stopwords=True)
            all_tokens1.extend(tokens)  # Объединяем токены
            
            # Сохраняем статистику
            filename = os.path.basename(file_path)
            self.files_stats1.append({
                'file': filename,
                'tokens': len(tokens),
                'unique': len(Counter(tokens))
            })
            print(f"  • {filename}: {len(tokens)} токенов, {len(Counter(tokens))} уникальных слов")
        
        # Загружаем произведения второго автора
        print(f"\n📚 {self.author2_name}:")
        all_tokens2 = []
        for file_path in self.author2_files:
            analyzer = TextAnalyzer(file_path)
            analyzer.load_text()
            tokens = analyzer.preprocess(remove_stopwords=True)
            all_tokens2.extend(tokens)
            
            filename = os.path.basename(file_path)
            self.files_stats2.append({
                'file': filename,
                'tokens': len(tokens),
                'unique': len(Counter(tokens))
            })
            print(f"  • {filename}: {len(tokens)} токенов, {len(Counter(tokens))} уникальных слов")
        
        self.tokens1 = all_tokens1
        self.tokens2 = all_tokens2
        
        # Общая статистика
        print(f"\n{'='*60}")
        print(f"ОБЩАЯ СТАТИСТИКА ПО АВТОРАМ")
        print(f"{'='*60}")
        print(f"\n{self.author1_name}:")
        print(f"  • Всего произведений: {len(self.author1_files)}")
        print(f"  • Всего токенов: {len(self.tokens1)}")
        print(f"  • Уникальных слов: {len(Counter(self.tokens1))}")
        
        print(f"\n{self.author2_name}:")
        print(f"  • Всего произведений: {len(self.author2_files)}")
        print(f"  • Всего токенов: {len(self.tokens2)}")
        print(f"  • Уникальных слов: {len(Counter(self.tokens2))}")
        
        return self.tokens1, self.tokens2
    
    def get_merged_unigrams(self, top_n: int = 20) -> Tuple[Dict, Dict]:
        """Получение униграмм для объединенных корпусов"""
        counter1 = Counter(self.tokens1)
        counter2 = Counter(self.tokens2)
        
        unigrams1 = dict(counter1.most_common(top_n))
        unigrams2 = dict(counter2.most_common(top_n))
        
        return unigrams1, unigrams2
    
    def get_merged_bigrams(self, top_n: int = 20) -> Tuple[Dict, Dict]:
        """Получение биграмм для объединенных корпусов"""
        # Создаем биграммы
        bigrams1 = [(self.tokens1[i], self.tokens1[i+1]) 
                    for i in range(len(self.tokens1) - 1)]
        bigrams2 = [(self.tokens2[i], self.tokens2[i+1]) 
                    for i in range(len(self.tokens2) - 1)]
        
        counter1 = Counter(bigrams1)
        counter2 = Counter(bigrams2)
        
        # Преобразуем в строки для удобства
        bigrams1_str = {f"{w1} {w2}": count for (w1, w2), count in counter1.most_common(top_n)}
        bigrams2_str = {f"{w1} {w2}": count for (w1, w2), count in counter2.most_common(top_n)}
        
        return bigrams1_str, bigrams2_str
    
    def compare_unigrams(self, top_n: int = 15):
        """Сравнение топ-униграмм двух авторов (по объединенным корпусам)"""
        unigrams1, unigrams2 = self.get_merged_unigrams(top_n)
        
        # Собираем все уникальные слова
        all_words = set(unigrams1.keys()) | set(unigrams2.keys())
        
        # Создаем данные для графика
        words = list(all_words)
        counts1 = [unigrams1.get(word, 0) for word in words]
        counts2 = [unigrams2.get(word, 0) for word in words]
        
        # Сортируем по суммарной частоте
        sorted_indices = np.argsort([counts1[i] + counts2[i] for i in range(len(words))])[::-1]
        words = [words[i] for i in sorted_indices[:top_n]]
        counts1 = [counts1[i] for i in sorted_indices[:top_n]]
        counts2 = [counts2[i] for i in sorted_indices[:top_n]]
        
        # Визуализация
        x = np.arange(len(words))
        width = 0.35
        
        plt.rcParams['font.family'] = 'monospace'
        fig, ax = plt.subplots(figsize=(14, 8))
        bars1 = ax.bar(x - width/2, counts1, width, label=self.author1_name, 
                       color='skyblue', edgecolor='black')
        bars2 = ax.bar(x + width/2, counts2, width, label=self.author2_name, 
                       color='lightcoral', edgecolor='black')
        
        ax.set_xlabel('Слова', fontsize=12)
        ax.set_ylabel('Частота', fontsize=12)
        ax.set_title(f'Сравнение топ-{top_n} слов\n{self.author1_name} vs {self.author2_name}', 
                     fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(words, rotation=45, ha='right')
        ax.legend(fontsize=11)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        return words, counts1, counts2
    
    def compare_bigrams(self, top_n: int = 15):
        """Сравнение топ-биграмм двух авторов"""
        bigrams1, bigrams2 = self.get_merged_bigrams(top_n)
        
        # Собираем все уникальные биграммы
        all_bigrams = set(bigrams1.keys()) | set(bigrams2.keys())
        
        # Создаем данные для графика
        bigram_list = list(all_bigrams)
        counts1 = [bigrams1.get(bigram, 0) for bigram in bigram_list]
        counts2 = [bigrams2.get(bigram, 0) for bigram in bigram_list]
        
        # Сортируем
        sorted_indices = np.argsort([counts1[i] + counts2[i] for i in range(len(bigram_list))])[::-1]
        bigram_list = [bigram_list[i] for i in sorted_indices[:top_n]]
        counts1 = [counts1[i] for i in sorted_indices[:top_n]]
        counts2 = [counts2[i] for i in sorted_indices[:top_n]]
        
        # Горизонтальная гистограмма
        y = np.arange(len(bigram_list))
        height = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 10))
        bars1 = ax.barh(y - height/2, counts1, height, label=self.author1_name, 
                        color='skyblue', edgecolor='black')
        bars2 = ax.barh(y + height/2, counts2, height, label=self.author2_name, 
                        color='lightcoral', edgecolor='black')
        
        ax.set_ylabel('Биграммы', fontsize=12)
        ax.set_xlabel('Частота', fontsize=12)
        ax.set_title(f'Сравнение топ-{top_n} биграмм\n{self.author1_name} vs {self.author2_name}', 
                     fontsize=12, fontweight='bold')
        ax.set_yticks(y)
        ax.set_yticklabels(bigram_list)
        ax.legend(fontsize=11)
        ax.grid(axis='x', alpha=0.3)
        ax.invert_yaxis()
        
        plt.tight_layout()
        plt.show()
        
        return bigram_list, counts1, counts2
    
    def find_characteristic_words(self, top_n: int = 15):
        """
        Нахождение слов, характерных для каждого автора
        (с учетом нормализации по объему корпуса)
        """
        print("\n" + "="*60)
        print(f"ХАРАКТЕРНЫЕ СЛОВА ДЛЯ КАЖДОГО АВТОРА")
        print("="*60)
        
        counter1 = Counter(self.tokens1)
        counter2 = Counter(self.tokens2)
        
        total1 = len(self.tokens1)
        total2 = len(self.tokens2)
        
        # Нормируем частоты
        norm1 = {word: count/total1 for word, count in counter1.items()}
        norm2 = {word: count/total2 for word, count in counter2.items()}
        
        # Находим слова, уникальные для каждого автора
        unique_to_1 = {}
        unique_to_2 = {}
        
        for word, freq1 in norm1.items():
            freq2 = norm2.get(word, 0)
            if freq1 > 0.0003 and freq2 == 0:  # Порог 0.03%
                unique_to_1[word] = freq1
        
        for word, freq2 in norm2.items():
            freq1 = norm1.get(word, 0)
            if freq2 > 0.0003 and freq1 == 0:
                unique_to_2[word] = freq2
        

        unique_to_1_sorted = sorted(unique_to_1.items(), key=lambda x: x[1], reverse=True)[:top_n]
        unique_to_2_sorted = sorted(unique_to_2.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        print(f"\n Слова, характерные для {self.author1_name}:")
        if unique_to_1_sorted:
            for word, freq in unique_to_1_sorted:
                print(f"  • '{word}' - {freq:.4f} (норм. частота)")
        else:
            print(" Нет уникальных слов (все слова есть у обоих авторов)")
        
        print(f"\n Слова, характерные для {self.author2_name}:")
        if unique_to_2_sorted:
            for word, freq in unique_to_2_sorted:
                print(f"  • '{word}' - {freq:.4f} (норм. частота)")
        else:
            print("Нет уникальных слов (все слова есть у обоих авторов)")
        
        return unique_to_1_sorted, unique_to_2_sorted
    
    def show_author_style_summary(self):

        print("\n" + "="*60)
        print(f"Стилистический протрет авторов")
        print("="*60)
        
        counter1 = Counter(self.tokens1)
        counter2 = Counter(self.tokens2)
        
        print(f"\n {self.author1_name}:")
        print(f"Топ-5 слов:")
        for word, count in counter1.most_common(5):
            print(f"    • '{word}' - {count} раз")
        
        print(f"\n {self.author2_name}:")
        print(f"Топ-5 слов:")
        for word, count in counter2.most_common(5):
            print(f"    • '{word}' - {count} раз")
        
        diversity1 = len(counter1) / len(self.tokens1)
        diversity2 = len(counter2) / len(self.tokens2)
        
        print(f"\n ЛЕКСИЧЕСКОЕ РАЗНООБРАЗИЕ:")
        print(f"  • {self.author1_name}: {diversity1:.4f}")
        print(f"  • {self.author2_name}: {diversity2:.4f}")
        
        if diversity1 > diversity2:
            print(f"  → {self.author1_name} использует более разнообразную лексику")
        else:
            print(f"  → {self.author2_name} использует более разнообразную лексику")
    
    def show_individual_file_stats(self):
    
        print("\n" + "="*60)
        print(f"Статистика по отдельным произведениям")
        print("="*60)
        
        print(f"\n {self.author1_name}:")
        for stats in self.files_stats1:
            print(f"  • {stats['file']}: {stats['tokens']} слов, {stats['unique']} уникальных")
        
        print(f"\n {self.author2_name}:")
        for stats in self.files_stats2:
            print(f"  • {stats['file']}: {stats['tokens']} слов, {stats['unique']} уникальных")


def main():
    

    tolstoy_files = [
        "texts/tolstoi.txt",
        "texts/tolstoi2.txt"
       
    ]
    
    petrov_files = [
        "texts/petrov.txt",
        "texts/petrov2.txt"
    ]
    
    # Создаем компаратор
    comparator = MultiTextComparator(
        tolstoy_files, 
        petrov_files,
        "Лев Толстой ('Воскресение', 'Детство')",
        "Ильф и Петров ('12 стульев', 'Золотой теленок')"
    )
    

    comparator.load_and_merge_authors()
    
    comparator.show_individual_file_stats()
    
    comparator.compare_unigrams(top_n=15)
    
    comparator.compare_bigrams(top_n=15)
    
    comparator.find_characteristic_words(top_n=15)
    
    comparator.show_author_style_summary()
    
    

if __name__ == "__main__":
    main()