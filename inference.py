import torch
from pathlib import Path
from llm_model import GQALanguageModel, ModelConfig
from train import SimpleTokenizer
import logging

logger = logging.getLogger(__name__)

class TextGenerator:
    """文本生成器"""
    
    def __init__(self, model_path, tokenizer, device='cuda'):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.tokenizer = tokenizer
        self.model = self._load_model(model_path)
    
    def _load_model(self, model_path):
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 重构配置
        config = ModelConfig(
            num_hidden_layers=4,
            num_attention_heads=8,
            num_kv_heads=4,
            head_dim=32,
            hidden_dim=256,
            intermediate_dim=512,
            vocab_size=0  # 将在构建词表后设置
        )
        config.vocab_size = len(self.tokenizer.char_to_id)
        
        # 创建和加载模型
        model = GQALanguageModel(config).to(self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        
        logger.info(f"从 {model_path} 加载模型")
        return model
    
    def generate(self, prompt, max_length=100, temperature=1.0, top_k=50):
        """
        生成文本
        
        Args:
            prompt: 初始文本提示
            max_length: 生成的最大长度
            temperature: 温度参数（越高越随机）
            top_k: Top-k 采样参数
        """
        # 编码提示
        input_ids = self.tokenizer.encode(prompt)
        input_ids = torch.tensor([input_ids], dtype=torch.long).to(self.device)
        
        generated_ids = input_ids.clone()
        
        with torch.no_grad():
            for _ in range(max_length):
                # 获取最后256个token（模型的seq_len）
                if generated_ids.shape[1] > 256:
                    model_input = generated_ids[:, -256:]
                else:
                    model_input = generated_ids
                
                # 前向传播
                logits = self.model(model_input)
                logits = logits[:, -1, :] / temperature  # 取最后一个位置的logits
                
                # Top-k 采样
                if top_k > 0:
                    top_k_logits, top_k_indices = torch.topk(logits, top_k)
                    # 在top_k中进行softmax
                    probs = torch.softmax(top_k_logits, dim=-1)
                    next_token = top_k_indices[0, torch.multinomial(probs[0], 1)]
                else:
                    probs = torch.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs[0], 1)
                
                generated_ids = torch.cat([generated_ids, next_token.unsqueeze(0)], dim=1)
        
        # 解码生成的文本
        generated_text = self.tokenizer.decode(generated_ids[0].cpu().numpy())
        return generated_text

def evaluate_model(model_path, test_text, tokenizer, device='cuda'):
    """评估模型困惑度"""
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    checkpoint = torch.load(model_path, map_location=device)
    config = ModelConfig()
    config.vocab_size = len(tokenizer.char_to_id)
    
    model = GQALanguageModel(config).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 编码测试文本
    token_ids = torch.tensor(tokenizer.encode(test_text), dtype=torch.long).unsqueeze(0).to(device)
    
    # 计算困惑度
    loss_fn = torch.nn.CrossEntropyLoss()
    total_loss = 0
    
    with torch.no_grad():
        for i in range(0, len(token_ids[0]) - 256, 128):
            input_ids = token_ids[:, i:i+256]
            target_ids = token_ids[:, i+1:i+257]
            
            logits = model(input_ids)
            logits = logits.reshape(-1, config.vocab_size)
            target_ids = target_ids.reshape(-1)
            
            loss = loss_fn(logits, target_ids)
            total_loss += loss.item()
    
    perplexity = torch.exp(torch.tensor(total_loss))
    logger.info(f"困惑度: {perplexity:.4f}")
    return perplexity

if __name__ == '__main__':
    # 示例：使用训练好的模型生成文本
    # 需要先运行 train_gqa_model.py
    
    logging.basicConfig(level=logging.INFO)
    
    # 构建分词器
    dataset_path = './dataset/yifu_split.txt'
    with open(dataset_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(text)
    
    # 创建生成器
    model_path = './checkpoints/best_model.pt'
    if Path(model_path).exists():
        generator = TextGenerator(model_path, tokenizer)
        
        # 生成文本
        prompt = "一名少女站在遮风的山壁高崖之间"
        generated = generator.generate(prompt, max_length=300)
        print(f"提示: {prompt}")
        print(f"生成: {generated}")
    else:
        print(f"模型文件不存在: {model_path}")