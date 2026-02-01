import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.optim as optim
from pathlib import Path
import json
from collections import Counter
import logging
from tqdm import tqdm
from llm_model import GQALanguageModel, ModelConfig

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class TextDataset(Dataset):
    """文本数据集类"""
    
    def __init__(self, text_path: str, tokenizer, seq_len: int = 256):
        self.seq_len = seq_len
        self.tokenizer = tokenizer
        
        # 读取文本
        with open(text_path, 'r', encoding='utf-8') as f:
            self.text = f.read()
        
        # 分词
        self.tokens = self.tokenizer.encode(self.text)
        logger.info(f"总词元数: {len(self.tokens)}")
    
    def __len__(self):
        # 确保有足够的词元来形成完整序列
        return max(0, len(self.tokens) - self.seq_len)
    
    def __getitem__(self, idx):
        # 输入: seq_len 个词元
        # 标签: 下一个词元（目标是预测下一个词）
        input_ids = self.tokens[idx:idx + self.seq_len]
        target_ids = self.tokens[idx + 1:idx + self.seq_len + 1]
        
        # 补充到相同长度
        if len(input_ids) < self.seq_len:
            input_ids = input_ids + [self.tokenizer.pad_token_id] * (self.seq_len - len(input_ids))
        if len(target_ids) < self.seq_len:
            target_ids = target_ids + [self.tokenizer.pad_token_id] * (self.seq_len - len(target_ids))
        
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(target_ids, dtype=torch.long)

class SimpleTokenizer:
    """简单的字符级分词器"""
    
    def __init__(self, vocab_size=None):
        self.vocab_size = vocab_size
        self.char_to_id = {}
        self.id_to_char = {}
        self.pad_token_id = 0
    
    def build_vocab(self, text: str):
        """从文本构建词表"""
        chars = set(text)
        # 保留0作为pad token
        self.char_to_id = {char: i + 1 for i, char in enumerate(sorted(chars))}
        self.char_to_id['<PAD>'] = 0
        self.id_to_char = {v: k for k, v in self.char_to_id.items()}
        self.vocab_size = len(self.char_to_id)
        logger.info(f"词表大小: {self.vocab_size}")
    
    def encode(self, text: str):
        """将文本编码为token ID"""
        return [self.char_to_id.get(char, 0) for char in text]
    
    def decode(self, token_ids):
        """将token ID解码为文本"""
        return ''.join(self.id_to_char.get(id, '<UNK>') for id in token_ids)

class Trainer:
    """模型训练类"""
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=10,
        checkpoint_dir='./checkpoints'
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.device = device
        self.num_epochs = num_epochs
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(exist_ok=True)
        self.loss_fn = nn.CrossEntropyLoss()
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for input_ids, target_ids in progress_bar:
            input_ids = input_ids.to(self.device)
            target_ids = target_ids.to(self.device)
            
            # 前向传播
            logits = self.model(input_ids)  # (batch, seq_len, vocab_size)
            
            # 计算损失
            # reshape logits和target_ids以计算交叉熵
            batch_size, seq_len, vocab_size = logits.shape
            logits_reshaped = logits.reshape(-1, vocab_size)
            target_reshaped = target_ids.reshape(-1)
            
            loss = self.loss_fn(logits_reshaped, target_reshaped)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            progress_bar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def validate(self):
        """验证模型"""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for input_ids, target_ids in tqdm(self.val_loader, desc="Validating"):
                input_ids = input_ids.to(self.device)
                target_ids = target_ids.to(self.device)
                
                logits = self.model(input_ids)
                batch_size, seq_len, vocab_size = logits.shape
                logits_reshaped = logits.reshape(-1, vocab_size)
                target_reshaped = target_ids.reshape(-1)
                
                loss = self.loss_fn(logits_reshaped, target_reshaped)
                total_loss += loss.item()
        
        avg_loss = total_loss / len(self.val_loader)
        return avg_loss
    
    def train(self):
        """完整训练循环"""
        best_val_loss = float('inf')
        
        for epoch in range(self.num_epochs):
            logger.info(f"Epoch {epoch + 1}/{self.num_epochs}")
            
            # 训练
            train_loss = self.train_epoch()
            logger.info(f"Train Loss: {train_loss:.4f}")
            
            # 验证
            val_loss = self.validate()
            logger.info(f"Val Loss: {val_loss:.4f}")
            
            # 保存最佳模型
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                self.save_checkpoint(epoch, val_loss, is_best=True)
            
            # 定期保存检查点
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(epoch, val_loss)
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
        }
        
        filename = 'best_model.pt' if is_best else f'checkpoint_epoch_{epoch}.pt'
        path = self.checkpoint_dir / filename
        torch.save(checkpoint, path)
        logger.info(f"Checkpoint saved: {path}")

def main():
    # 配置
    config = ModelConfig(
        num_hidden_layers=4,
        num_attention_heads=8,
        num_kv_heads=4,
        head_dim=32,
        hidden_dim=256,
        intermediate_dim=512,
        vocab_size=0  # 将在构建词表后设置
    )
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 数据集路径
    dataset_path = './dataset/yifu_split.txt'
    
    # 检查文件是否存在
    if not Path(dataset_path).exists():
        logger.error(f"数据集文件不存在: {dataset_path}")
        return
    
    # 构建分词器
    logger.info("构建分词器...")
    with open(dataset_path, 'r', encoding='utf-8') as f:
        text = f.read()
    
    tokenizer = SimpleTokenizer()
    tokenizer.build_vocab(text)
    config.vocab_size = tokenizer.vocab_size
    
    # 创建数据集
    logger.info("创建数据集...")
    dataset = TextDataset(dataset_path, tokenizer, seq_len=256)
    
    # 划分训练集和验证集（80-20）
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, 
        [train_size, val_size]
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0
    )
    
    logger.info(f"训练样本数: {len(train_dataset)}")
    logger.info(f"验证样本数: {len(val_dataset)}")
    
    # 创建模型
    logger.info("创建模型...")
    model = GQALanguageModel(config)
    model = model.to(device)
    
    # 计算模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型参数总数: {total_params:,}")
    
    # 创建优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=1e-3,
        weight_decay=1e-5
    )
    
    # 创建学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=10,
        eta_min=1e-5
    )
    
    # 创建训练器并开始训练
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=10,
        checkpoint_dir='./checkpoints'
    )
    
    logger.info("开始训练...")
    trainer.train()
    logger.info("训练完成!")

if __name__ == '__main__':
    main()