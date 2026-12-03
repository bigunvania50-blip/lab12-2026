# Імпорт необхідних бібліотек
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from ucimlrepo import fetch_ucirepo

# Робочою папкою робимо корінь репозиторію (папку над src),
# щоб PNG-файли з графіками зберігалися в кореневій папці
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# Щоб таблиці у консолі виводилися повністю (без "...")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 200)

sns.set_theme(style="whitegrid")


# --- Етап 1: Завантаження даних ---
# Замініть '186' на ID обраного вами набору даних з UCI Machine Learning Repository.
# Посилання на репозиторій: https://archive.ics.uci.edu/ml/index.php

# ===== 1. Завантаження даних (Wine Quality, ID 186) =====
wine = fetch_ucirepo(id=186)
X = wine.data.features
y = wine.data.targets
df = pd.concat([X, y], axis=1)

# ===== 2. Аналіз даних =====
print("Метадані:")
print(wine.metadata)
print("\nІнформація про змінні:")
print(wine.variables)
print("\nРозмір таблиці (рядків, стовпців):", df.shape)
print("\nПерші 5 рядків датасету:")
print(df.head())
print("\nОписова статистика:")
print(df.describe())
print("\nКількість вин за оцінкою якості:")
print(df['quality'].value_counts().sort_index())

# ===== 3. Графіки =====

# Графік 1: гістограма вмісту алкоголю
plt.figure(figsize=(8, 6))
sns.histplot(df['alcohol'], bins=30, kde=True, color='purple')
mean_alcohol = df['alcohol'].mean()
plt.axvline(mean_alcohol, color='red', linestyle='--', label=f'Середнє = {mean_alcohol:.2f}%')
plt.title("Розподіл вмісту алкоголю у вині")
plt.xlabel("Вміст алкоголю (% об.)")
plt.ylabel("Кількість вин")
plt.legend()
plt.savefig("histogram.png")
plt.close()

# Графік 2: діаграма розсіювання (алкоголь і густина, колір - якість)
plt.figure(figsize=(8, 6))
sns.scatterplot(x='alcohol', y='density', hue='quality', palette='viridis', alpha=0.6, legend='full', data=df)
plt.title("Залежність густини вина від вмісту алкоголю")
plt.xlabel("Вміст алкоголю (% об.)")
plt.ylabel("Густина (г/см³)")
# Обмежуємо вісь Y, щоб кілька викидів (густина > 1.005) не стискали основну частину точок
plt.ylim(0.985, 1.005)
plt.legend(title="Якість", loc="upper right")
plt.savefig("scatterplot.png")
plt.close()

# Графік 3: стовпчикова діаграма (середній вміст алкоголю для кожної оцінки якості)
mean_alcohol_by_quality = df.groupby('quality')['alcohol'].mean()
plt.figure(figsize=(8, 6))
plt.bar(mean_alcohol_by_quality.index, mean_alcohol_by_quality.values, color='teal', label='Середній вміст алкоголю')
plt.xticks(mean_alcohol_by_quality.index)
plt.title("Середній вміст алкоголю залежно від якості вина")
plt.xlabel("Оцінка якості (0-10)")
plt.ylabel("Середній вміст алкоголю (% об.)")
plt.legend()
plt.savefig("barplot.png")
plt.close()

# Графік 4: теплова карта кореляцій
plt.figure(figsize=(10, 8))
correlation_matrix = df.corr(numeric_only=True)
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', annot_kws={'size': 8},
            cbar_kws={'label': 'Коефіцієнт кореляції'})
plt.title("Теплова карта кореляцій показників вина")
plt.tight_layout()
plt.savefig("heatmap.png")
plt.close()

print("\nГотово! Графіки збережено: histogram.png, scatterplot.png, barplot.png, heatmap.png")