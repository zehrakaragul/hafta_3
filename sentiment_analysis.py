# zehra_karagul_hafta3.py

import torch
import time
import psutil
from transformers import pipeline

def measure_performance(model_pipeline, text, task_name):
    """Model performansını ölçer"""
    start_time = time.time()
    start_memory = psutil.virtual_memory().used / 1e9
    
    # Model çalıştır
    if task_name == "text_generation":
        result = model_pipeline(text, max_length=50, num_return_sequences=1, do_sample=False)
    elif task_name == "sentiment_analysis":
        result = model_pipeline(text)
    elif task_name == "summarization":
        result = model_pipeline(text, max_length=30, min_length=10, do_sample=False)
    else:
        result = model_pipeline(text)
    
    end_time = time.time()
    end_memory = psutil.virtual_memory().used / 1e9
    
    return {
        'task': task_name,
        'time': round(end_time - start_time, 3),
        'memory': round(end_memory - start_memory, 2), 
        'result': result
    }

def main():
    # Test metni
    test_text = (
    "Artificial Intelligence is transforming the world in incredible ways. "
    "Python has become one of the most popular languages for AI development because of its simplicity and strong ecosystem. "
    "Many developers love using Python for building deep learning models, data analysis, and automation. "
    "It's amazing how quickly you can create powerful tools that can understand language or recognize images."
)
    
    print("🤖 Model Performance Analyzer")
    print("=" * 40)
    print(f"Test Text: {test_text}\n")
    
    # 1. GPT-2 Pipeline oluşturun
    print("📦 Loading GPT-2...")
    gpt2_pipeline = pipeline("text-generation", model="distilgpt2")
    
    # 2. BERT Pipeline oluşturun  
    print("📦 Loading BERT...")
    bert_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
    
    # 3. T5 Pipeline oluşturun
    print("📦 Loading T5...")
    t5_pipeline = pipeline("summarization", model="t5-small")
    
    print("✅ All models loaded!\n")
    
    # 4. Her modeli test edin
    print("🧪 Testing Models...\n")
    
    gpt2_results = measure_performance(gpt2_pipeline, test_text, "text_generation")
    bert_results = measure_performance(bert_pipeline, test_text, "sentiment_analysis")
    t5_results = measure_performance(t5_pipeline, test_text, "summarization")
    
    # 5. Sonuçları yazdırın
    print("📊 GPT-2 Results:")
    print(f"- Task: Text Generation")
    print(f"- Time: {gpt2_results['time']} seconds")
    print(f"- Memory: {abs(gpt2_results['memory'])} GB")
    print(f"- Output: {gpt2_results['result'][0]['generated_text'][:100]}...\n")
    
    print("📊 BERT Results:")
    print(f"- Task: Sentiment Analysis")
    print(f"- Time: {bert_results['time']} seconds")
    print(f"- Memory: {abs(bert_results['memory'])} GB")
    print(f"- Output: {bert_results['result'][0]['label']} (confidence: {bert_results['result'][0]['score']:.2f})\n")
    
    print("📊 T5 Results:")
    print(f"- Task: Summarization")
    print(f"- Time: {t5_results['time']} seconds")
    print(f"- Memory: {abs(t5_results['memory'])} GB")
    print(f"- Output: {t5_results['result'][0]['summary_text']}\n")
    
    # 6. Performans Özeti
    print("🏆 Performance Summary:")
    print("-" * 40)
    
    models = [
        ("GPT-2", gpt2_results['time'], gpt2_results['memory']),
        ("BERT", bert_results['time'], bert_results['memory']),
        ("T5", t5_results['time'], t5_results['memory'])
    ]
    
    fastest = min(models, key=lambda x: x[1])
    lightest = min(models, key=lambda x: x[2])
    
    print(f"- Fastest Model: {fastest[0]} ({fastest[1]}s)")
    print(f"- Most Memory Efficient: {lightest[0]} ({lightest[2]}GB)")
    print("- Best for Generation: GPT-2")
    print("- Best for Analysis: BERT")
    print("- Best for Summarization: T5\n")
    
    # 7. Öneriler
    print("💡 Recommendation:")
    print("- For quick sentiment analysis, use BERT.")
    print("- For creative text generation, use GPT-2.")
    print("- For summarizing long texts, use T5.\n")
    
    print("✅ Analiz tamamlandı!")

if __name__ == "__main__":
    main()
