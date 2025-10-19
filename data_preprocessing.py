# data_preprocessing.py
import pandas as pd
import re
import jieba
from sklearn.model_selection import train_test_split

def clean_text(text):
    """
    清洗文本数据
    """
    if pd.isna(text):
        return ""
    
    # 移除特殊字符和多余空格，但保留中文标点用于情感表达
    text = str(text)
    # 移除URL
    text = re.sub(r'http\S+', '', text)
    # 移除@提及
    text = re.sub(r'@\w+', '', text)
    # 移除多余空格
    text = re.sub(r'\s+', ' ', text)
    
    return text.strip()

def simple_data_augmentation(text, label):
    """
    简单的数据增强
    """
    augmented = []
    
    # 同义词替换（简化版）
    synonyms = {
        '很好': '不错',
        '不错': '很好', 
        '喜欢': '满意',
        '满意': '喜欢',
        '推荐': '建议',
        '建议': '推荐'
    }
    
    for old, new in synonyms.items():
        if old in text:
            new_text = text.replace(old, new)
            augmented.append((new_text, label))
            break
    
    return augmented

def preprocess_data():
    """
    主预处理函数
    """
    print("开始数据预处理...")
    
    # 读取数据
    df = pd.read_csv('sample_ecommerce_reviews.csv')
    print(f"原始数据形状: {df.shape}")
    
    # 数据清洗
    df['text_clean'] = df['text'].apply(clean_text)
    
    # 移除空文本
    df = df[df['text_clean'].str.len() > 0]
    print(f"清洗后数据形状: {df.shape}")
    
    # 数据增强（由于数据量小）
    augmented_data = []
    for _, row in df.iterrows():
        augmented = simple_data_augmentation(row['text_clean'], row['label'])
        augmented_data.extend(augmented)
    
    # 添加增强数据
    if augmented_data:
        aug_df = pd.DataFrame(augmented_data, columns=['text_clean', 'label'])
        df = pd.concat([df[['text_clean', 'label']], aug_df], ignore_index=True)
        print(f"数据增强后形状: {df.shape}")
    
    # 划分训练集和验证集
    train_df, val_df = train_test_split(
        df, 
        test_size=0.2, 
        random_state=42,
        stratify=df['label']  # 保持标签分布
    )
    
    print(f"训练集大小: {len(train_df)}")
    print(f"验证集大小: {len(val_df)}")
    print("\n训练集标签分布:")
    print(train_df['label'].value_counts().sort_index())
    print("\n验证集标签分布:") 
    print(val_df['label'].value_counts().sort_index())
    
    # 保存处理后的数据
    train_df.to_csv('train_data.csv', index=False, encoding='utf-8')
    val_df.to_csv('val_data.csv', index=False, encoding='utf-8')
    
    print("\n✅ 数据预处理完成！")
    print("生成的文件:")
    print("- train_data.csv (训练集)")
    print("- val_data.csv (验证集)")
    
    return train_df, val_df

if __name__ == "__main__":
    preprocess_data()
