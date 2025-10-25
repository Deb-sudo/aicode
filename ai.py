"""
AI Image Generation and Text Analysis Application
Uses Hugging Face Transformers and Diffusers libraries
"""

import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from transformers import pipeline, AutoTokenizer, AutoModel
import os
from pathlib import Path


class AIMultiModalApp:
    """
    Application that combines text analysis and image generation
    using Transformers and Diffusers libraries
    """
    
    def __init__(self):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"🔧 Using device: {self.device}")
        
        # Initialize models
        self.text_generator = None
        self.sentiment_analyzer = None
        self.image_generator = None
        
    def setup_text_models(self):
        """Initialize Transformers-based text models"""
        print("\n📝 Loading Transformers models...")
        
        # Text generation model
        print("  ⏳ Loading text generation model...")
        self.text_generator = pipeline(
            "text-generation",
            model="gpt2",
            device=0 if self.device == "cuda" else -1
        )
        
        # Sentiment analysis model
        print("  ⏳ Loading sentiment analysis model...")
        self.sentiment_analyzer = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=0 if self.device == "cuda" else -1
        )
        
        print("  ✅ Transformers models loaded!")
        
    def setup_image_model(self, model_id="stabilityai/stable-diffusion-2-1-base"):
        """Initialize Diffusers-based image generation model"""
        print("\n🎨 Loading Diffusers image generation model...")
        
        try:
            # Load Stable Diffusion pipeline
            self.image_generator = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                safety_checker=None
            )
            
            # Optimize scheduler for faster generation
            self.image_generator.scheduler = DPMSolverMultistepScheduler.from_config(
                self.image_generator.scheduler.config
            )
            
            # Move to device
            self.image_generator = self.image_generator.to(self.device)
            
            # Enable memory optimizations
            if self.device == "cuda":
                self.image_generator.enable_attention_slicing()
                
            print("  ✅ Diffusers model loaded!")
            
        except Exception as e:
            print(f"  ⚠️ Could not load image model: {e}")
            print("  ℹ️ You may need to login: huggingface-cli login")
            
    def analyze_sentiment(self, text):
        """Analyze sentiment of text using Transformers"""
        if not self.sentiment_analyzer:
            print("❌ Sentiment analyzer not initialized!")
            return None
            
        print(f"\n🔍 Analyzing sentiment for: '{text}'")
        result = self.sentiment_analyzer(text)[0]
        
        print(f"  📊 Result: {result['label']} (confidence: {result['score']:.2%})")
        return result
        
    def generate_text(self, prompt, max_length=50):
        """Generate text using Transformers"""
        if not self.text_generator:
            print("❌ Text generator not initialized!")
            return None
            
        print(f"\n✍️ Generating text from prompt: '{prompt}'")
        result = self.text_generator(
            prompt,
            max_length=max_length,
            num_return_sequences=1,
            temperature=0.8
        )[0]
        
        generated_text = result['generated_text']
        print(f"  📝 Generated: {generated_text}")
        return generated_text
        
    def generate_image(self, prompt, output_path="generated_image.png", num_inference_steps=25):
        """Generate image using Diffusers"""
        if not self.image_generator:
            print("❌ Image generator not initialized!")
            return None
            
        print(f"\n🎨 Generating image from prompt: '{prompt}'")
        print(f"  ⏳ Running {num_inference_steps} inference steps...")
        
        try:
            # Generate image
            with torch.autocast(self.device):
                image = self.image_generator(
                    prompt,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=7.5
                ).images[0]
            
            # Save image
            image.save(output_path)
            print(f"  ✅ Image saved to: {output_path}")
            return image
            
        except Exception as e:
            print(f"  ❌ Error generating image: {e}")
            return None
    
    def creative_workflow(self, initial_prompt):
        """
        Complete workflow combining both libraries:
        1. Generate creative text based on prompt (Transformers)
        2. Analyze sentiment of generated text (Transformers)
        3. Generate image based on the text (Diffusers)
        """
        print("\n" + "="*60)
        print("🚀 CREATIVE AI WORKFLOW")
        print("="*60)
        
        # Step 1: Generate text
        generated_text = self.generate_text(initial_prompt, max_length=60)
        
        if generated_text:
            # Step 2: Analyze sentiment
            sentiment = self.analyze_sentiment(generated_text)
            
            # Step 3: Create image prompt based on sentiment
            if sentiment and self.image_generator:
                mood = "bright and cheerful" if sentiment['label'] == "POSITIVE" else "moody and atmospheric"
                image_prompt = f"{generated_text[:100]}, {mood}, digital art, highly detailed"
                
                self.generate_image(
                    image_prompt,
                    output_path=f"output_{sentiment['label'].lower()}.png"
                )


def demo_transformers_features():
    """Demonstrate various Transformers capabilities"""
    print("\n" + "="*60)
    print("📚 TRANSFORMERS LIBRARY FEATURES")
    print("="*60)
    
    # Named Entity Recognition
    print("\n1️⃣ Named Entity Recognition")
    ner_pipeline = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english")
    text = "Elon Musk founded SpaceX in California"
    entities = ner_pipeline(text)
    for entity in entities:
        print(f"  • {entity['word']}: {entity['entity']} (confidence: {entity['score']:.2%})")
    
    # Question Answering
    print("\n2️⃣ Question Answering")
    qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
    context = "The Hugging Face Transformers library provides thousands of pretrained models."
    question = "What does the Transformers library provide?"
    answer = qa_pipeline(question=question, context=context)
    print(f"  Q: {question}")
    print(f"  A: {answer['answer']} (confidence: {answer['score']:.2%})")
    
    # Text Summarization
    print("\n3️⃣ Text Summarization")
    summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
    long_text = """
    Artificial intelligence is transforming industries worldwide. From healthcare to finance,
    AI systems are being deployed to solve complex problems. Machine learning models can now
    analyze vast amounts of data and make predictions with remarkable accuracy. The field
    continues to evolve rapidly with new breakthroughs happening regularly.
    """
    summary = summarizer(long_text, max_length=50, min_length=20, do_sample=False)
    print(f"  📄 Summary: {summary[0]['summary_text']}")


def demo_diffusers_features():
    """Demonstrate various Diffusers capabilities"""
    print("\n" + "="*60)
    print("🎨 DIFFUSERS LIBRARY FEATURES")
    print("="*60)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("\n1️⃣ Text-to-Image Generation")
    print("  ℹ️ Loads Stable Diffusion model for image generation")
    print("  ℹ️ Supports: SD 1.5, SD 2.1, SDXL, and custom models")
    
    print("\n2️⃣ Image-to-Image Translation")
    print("  ℹ️ Can modify existing images based on text prompts")
    
    print("\n3️⃣ Inpainting")
    print("  ℹ️ Fill in masked parts of images intelligently")
    
    print("\n4️⃣ Schedulers")
    print("  ℹ️ Multiple sampling algorithms available:")
    print("     • DPM-Solver (fast)")
    print("     • DDIM (deterministic)")
    print("     • Euler (stable)")
    print("     • PNDM (high quality)")


def main():
    """Main execution function"""
    print("""
╔══════════════════════════════════════════════════════════════╗
║   AI Multi-Modal Application                                  ║
║   Using Hugging Face Transformers + Diffusers                ║
╚══════════════════════════════════════════════════════════════╝
    """)
    
    # Check PyTorch installation
    print(f"🔧 PyTorch version: {torch.__version__}")
    print(f"🔧 CUDA available: {torch.cuda.is_available()}")
    
    # Show library demos
    demo_transformers_features()
    demo_diffusers_features()
    
    # Interactive mode
    print("\n" + "="*60)
    print("🎮 INTERACTIVE MODE")
    print("="*60)
    
    app = AIMultiModalApp()
    
    # Ask user what to load
    print("\nWhat would you like to do?")
    print("1. Text analysis only (lightweight)")
    print("2. Image generation only (requires GPU recommended)")
    print("3. Full workflow (both - requires significant resources)")
    print("4. Quick demo (text only)")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == "1":
        app.setup_text_models()
        
        # Text examples
        app.analyze_sentiment("I absolutely love using AI tools! They're amazing!")
        app.analyze_sentiment("This is frustrating and disappointing.")
        app.generate_text("Once upon a time in a world of AI", max_length=80)
        
    elif choice == "2":
        app.setup_image_model()
        
        prompt = input("\n🎨 Enter image prompt (or press Enter for default): ").strip()
        if not prompt:
            prompt = "a serene landscape with mountains and a lake, digital art"
        
        app.generate_image(prompt, num_inference_steps=30)
        
    elif choice == "3":
        app.setup_text_models()
        app.setup_image_model()
        
        prompt = input("\n✍️ Enter initial text prompt: ").strip()
        if not prompt:
            prompt = "In a futuristic city where AI and humans coexist"
        
        app.creative_workflow(prompt)
        
    elif choice == "4":
        # Quick demo without loading heavy models
        print("\n✨ Quick demo of library capabilities...")
        app.setup_text_models()
        app.analyze_sentiment("AI security is important for safe deployments!")
        app.generate_text("The future of artificial intelligence", max_length=40)
        
    else:
        print("Invalid choice. Exiting.")
        return
    
    print("\n✅ Application completed successfully!")
    print("📦 This code uses both 'transformers' and 'diffusers' libraries")
    print("🔍 You can now scan this with Snyk AI-BOM to detect these dependencies!")


if __name__ == "__main__":
    main()
