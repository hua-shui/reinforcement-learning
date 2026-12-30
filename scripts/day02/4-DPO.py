from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import numpy as np
import os
import datasets
from dataclasses import dataclass
from torch import nn

device = "cuda" if torch.cuda.is_available() else "cpu"
model_path = "./gpt2-sft"

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype="auto",
    device_map="auto")
ref_model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype="auto",
    device_map="auto")

tokenizer = AutoTokenizer.from_pretrained(model_path)

model.generation_config.do_sample = True
model.generation_config.eos_token_id = [151645, 151643]
model.generation_config.pad_token_id = 151643
model.generation_config.temperature = 0.7
model.generation_config.top_p = 0.8
model.generation_config.top_k = 20
model.generation_config.repetition_penalty = 1.05

print(model.generation_config)

@dataclass
class DPOConfig:
    max_length: int = 1700  # 补全最大长度,根据自身具备的算力条件进行自适应更改
    batch_size: int = 2
    gradient_accumulation_steps: int = 8 # 梯度累积
    beta: float = 0.5  # β是dpo公式中的超参数
    log_iter: int = 100
    max_lr: float = 1e-6
    min_lr: float = 1e-7
    warmup_steps: int = 300 # 预热步骤

def tokenize(data):
    input_ids = tokenizer.apply_chat_template(
        data,
        tokenize = True,
        add_generation_prompt = False,
        truncation = True,
        max_length = DPOConfig.max_length,
    )
    return input_ids

binarized_data  = datasets.load_dataset('HuggingFaceH4/ultrafeedback_binarized')

# 手动生成偏好数据的input_ids
chosen_input_ids_list = []
i = 0
while True:
    data = binarized_data["train_sft"][i]['chosen']
    data.insert(
        0,
        {"content":"You are a helpful assistant","role": "system"}
    )
    input_ids = tokenize(data)
    chosen_input_ids_list.append(input_ids)
    i += 1
    if i % 30000 == 0:
        print(f"Processed {i} examples")
        break

#############################################################################
# 手动生成不偏好数据的input_ids
rejected_input_ids_list = []
i = 0
while True:
    data = binarized_data["train_sft"][i]['rejected']
    data.insert(
        0,
        {"content": "You are a helpful assistant", "role": "system"}
    )
    input_ids = tokenize(data)
    rejected_input_ids_list.append(input_ids)
    i += 1
    if i % 30000 == 0:
        print(f"Processed {i} examples")
        break

## 确保数据条数一致
assert len(chosen_input_ids_list) == len(rejected_input_ids_list)

beta = DPOConfig.beta # β超参数
batch_size = DPOConfig.batch_size
gradient_accumulation_steps = DPOConfig.gradient_accumulation_steps
log_iter = DPOConfig.log_iter
max_lr = DPOConfig.max_lr
min_lr = DPOConfig.min_lr
warmup_steps = DPOConfig.warmup_steps
total_steps = len(chosen_input_ids_list) // batch_size
optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr)

#线性预热
def linear_warmup(current_step, warmup_steps, max_lr):
    if current_step < warmup_steps:
        return max_lr * current_step / warmup_steps
    else:
        return max_lr

#余弦预热
def cosine_decay(current_step, warmup_steps, total_steps, max_lr, min_lr):
    if current_step < warmup_steps:
        return linear_warmup(current_step, warmup_steps, max_lr)
    else:
        progress = (current_step - warmup_steps) \
                 / (total_steps - warmup_steps)
        decay = 0.5 * (1 + np.cos(np.pi * progress))
        return (max_lr - min_lr) * decay + min_lr


def create_answer_mask(input_ids, tokenizer):
    """
    创建仅对助手回答部分计算损失的掩码
    Args:
        input_ids: 输入token序列 [batch_size, seq_len]
        tokenizer: 分词器
    Returns:
        answer_mask: 助手回答部分为1，其他部分为0的掩码
    """
    batch_size, seq_len = input_ids.shape # 批次大小,序列长度
    answer_mask = torch.zeros_like(input_ids)

    eos_token_id = tokenizer.encode("<|im_end|>")[0]# 看自己模型是什么样就用什么

    for batch_index in range(batch_size):
        #找到所有结束符的位置
        eos_positions = torch.where(
            input_ids[batch_index] == eos_token_id
        )[0].tolist()

        if len(eos_positions) <2: # 至少需要user和assistant各一个结束标记
            continue

        # 解析对话轮次
        user_ends, assistant_ends = _parse_conversation_turns(eos_positions)

        # 为每个助手回答设置掩码
        _set_answer_masks(
            answer_mask[batch_index],
            user_ends,
            assistant_ends,
            seq_len
        )

    return answer_mask


def _parse_conversation_turns(eos_positions):
    """
    解析对话轮次，分离用户和助手的结束位置
    对话格式：
    <|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n{assistant_msg}<|im_end|>\n
    eos_positions[0]: system结束 (如果有)
    eos_positions[1]: 第1轮user结束
    eos_positions[2]: 第1轮assistant结束
    eos_positions[3]: 第2轮user结束
    eos_positions[4]: 第2轮assistant结束
    ...
    """
    # 跳过系统提示词部分
    conversation_eos = eos_positions[1:]

    user_ends = [pos + 1 for pos in conversation_eos[::2]]
    assistant_ends = [pos + 1 for pos in conversation_eos[1::2]]
    return user_ends, assistant_ends


def _set_answer_masks(mask, user_ends, assistant_ends, seq_len):
    """
    为每个助手回答设置掩码
    Args:
        mask: 掩码参数
        user_ends: 用户结束位置列表
        assistant_ends: 助手结束位置列表
        seq_len: 序列长度
    """
    num_user_turns = len(user_ends)
    num_assistant_turns = len(assistant_ends)

    if num_user_turns == num_assistant_turns:
        for user_end, assistant_end in zip(user_ends, assistant_ends):
            answer_start = user_end + 3
            answer_end = assistant_end - 1
            mask[answer_start:answer_end] = 1

    elif num_user_turns == num_assistant_turns + 1:
        # 未完成对话,助手回答最后被截断了
        for user_end, assistant_end in zip(user_ends[:-1], assistant_ends):
            answer_start = user_end + 3
            answer_end = assistant_end - 1
            mask[answer_start:answer_end] = 1

        #处理最后一轮被阶段的助手回答
        last_user_end = user_ends[-1]
        last_answer_start = last_user_end + 3
        mask[last_answer_start:] = 1


def _compute_average_log_probability(logits, target_labels, mask):
    """
    计算带掩码的平均对数概率
    Args:
        logits: 模型输出 [batch_size, seq_len, vocab_size]
        target_labels: 目标标签 [batch_size, seq_len]
        mask: 计算掩码 [batch_size, seq_len]
    Returns:
        average_log_prob: 每个样本的平均对数概率 [batch_size]
    """
    # 计算概率
    probabilities = torch.softmax(logits, dim=-1)

    #计算对数概率
    log_probabilities = torch.log(probabilities)

    #获取目标token的对数概率
    gathered_log_probs = torch.gather(log_probabilities, dim=-1, index=target_labels.unsqueeze(2)).squeeze(2)

    masked_log_probs = torch.mul(gathered_log_probs, mask)
    #求和再平均
    return masked_log_probs.sum(dim=-1)/mask.sum(dim = -1)

model.train()

# ==================== 训练指标记录列表 ====================
training_losses = []
# 偏好的回答的概率
preferred_log_probabilities = []
# 讨厌的回答的概率
rejected_log_probabilities = []
# 偏好的回答的奖励
preferred_rewards = []
# 讨厌的回答的奖励
rejected_rewards = []
reward_margins = []

model.zero_grad()  # 训练开始时清空梯度
skipped_batches_count = 0
total_batches = len(chosen_input_ids_list) // batch_size

for batch_index in range(total_batches):
    # 获取当前批次的数据对
    preferred_batch_sequences = chosen_input_ids_list[
                                batch_index * batch_size:(batch_index + 1) * batch_size]
    rejected_batch_sequences = rejected_input_ids_list[
                               batch_index * batch_size:(batch_index + 1) * batch_size]

    # 计算各自批次的最大序列长度
    preferred_max_length = max([len(sequence) for sequence in preferred_batch_sequences])
    rejected_max_length = max([len(sequence) for sequence in rejected_batch_sequences])

    pad_token_id = model.generation_config.eos_token_id[-1]

    # 偏好数据填充处理
    preferred_padded_sequences = []
    for seq_inx in range(batch_size):
        original_sequence = preferred_batch_sequences[seq_inx]
        #计算填充多少pad
        padding_length = preferred_max_length - len(original_sequence)
        #在训练数据的末尾填充pad
        padded_sequence = nn.functional.pad(
            torch.tensor(original_sequence),
            (0,padding_length),
            mode = "constant",
            value=pad_token_id).tolist()
        preferred_padded_sequences.append(padded_sequence)
    preferred_batch_tensor = torch.tensor(preferred_padded_sequences)

    # 讨厌数据填充处理
    rejected_padded_sequences = []
    for seq_inx in range(batch_size):
        original_sequence = rejected_batch_sequences[seq_inx]
        #计算填充多少pad
        padding_length = rejected_max_length - len(original_sequence)
        #在训练数据的末尾填充pad
        padded_sequence = nn.functional.pad(
            torch.tensor(original_sequence),
            (0,padding_length),
            mode = "constant",
            value=pad_token_id).tolist()
        rejected_padded_sequences.append(padded_sequence)
    rejected_batch_tensor = torch.tensor(rejected_padded_sequences)

    ## ==================== 构建输入输出对 ====================
    # 构建因果语言模型的输入输出对：x->y（下一个词预测）
    # 模型的输入：偏好的回答
    preferred_model_inputs = preferred_batch_tensor[:, :-1].to(device)
    # 真实的标签
    preferred_target_labels = preferred_batch_tensor[:, 1:].to(device)

    rejected_model_inputs = rejected_batch_tensor[:, :-1].to(device)
    rejected_target_labels = rejected_batch_tensor[:, 1:].to(device)

    ## ==================== 构建训练掩码 ====================

    # 构建掩码矩阵：padding_mask（忽略填充token）+ answer_mask（只关注回答部分）

    # pad_token_id 对应的置为 0 ，其它置为 1 。
    preferred_padding_mask = torch.where(
        preferred_target_labels == pad_token_id,
        0,
        1
    )
    rejected_padding_mask = torch.where(
        rejected_target_labels == pad_token_id,
        0,
        1
    )

    # 助手回答的掩码：将助手回答的部分掩码为 1 。其它都是 0 。
    preferred_answer_mask = create_answer_mask(
        preferred_model_inputs,
        tokenizer
    )
    rejected_answer_mask = create_answer_mask(
        rejected_model_inputs,
        tokenizer
    )

    # 最终掩码：取交集
    preferred_final_mask = (preferred_padding_mask & preferred_answer_mask)
    rejected_final_mask = (rejected_padding_mask & rejected_answer_mask)

    ## ==================== 批次有效性检查 ====================
    preferred_min_tokens = preferred_final_mask.sum(dim=-1).min.preferred_min_tokens()
    rejected_min_tokens = rejected_final_mask.sum(dim=-1).min.rejected_min_tokens()
    if preferred_min_tokens == 0 or rejected_min_tokens == 0:
        skipped_batches_count += 1
        continue# 跳过无效批次

    ## ==================== 模型前向传播 ====================

    # 训练模型对偏好数据的前向传播
    preferred_logits = model(preferred_model_inputs).logits
    torch.cuda.empty_cache()# 清空缓存
    torch.cuda.ipc_collect()# 释放显存

    rejected_logits = model(rejected_model_inputs).logits
    torch.cuda.empty_cache()  # 清空缓存
    torch.cuda.ipc_collect()  # 释放显存

    # 获取参考模型的输出
    with torch.no_grad():
        reference_preferred_logits = ref_model(preferred_model_inputs).logits.reference_preferred_logits()
        reference_rejected_logits = ref_model(rejected_model_inputs).logits.reference_rejected_logits()


    ## ==================== DPO损失计算 ====================
    preferred_log_prob = _compute_average_log_probability(preferred_logits, preferred_target_labels, preferred_final_mask)
    rejected_log_prob = _compute_average_log_probability(rejected_logits, rejected_target_labels, rejected_final_mask)

    ### 参考模型的对数概率
    reference_preferred_log_prob = _compute_average_log_probability(
        reference_preferred_logits,
        preferred_target_labels,
        preferred_final_mask
    )
    reference_rejected_log_prob = _compute_average_log_probability(
        reference_rejected_logits,
        rejected_target_labels,
        rejected_final_mask
    )

    ## ==================== 奖励和边际计算 ====================
    preferred_implicit_reward = beta * (preferred_log_prob - reference_preferred_log_prob)
    rejected_implicit_reward = beta * (rejected_log_prob - reference_rejected_log_prob)

    # 计算奖励边际 (偏好数据应该有更高的奖励)
    reward_margin = preferred_implicit_reward - rejected_implicit_reward

    # DPO损失：-log(sigmoid(margin))
    preference_probability = torch.nn.functional.sigmoid(reward_margin)
    sample_losses = -torch.log(preference_probability)

    # 批次平均损失 + 梯度累积
    batch_average_loss = torch.nanmean(sample_losses) / gradient_accumulation_steps

    ## ==================== 反向传播和优化 ====================

    batch_average_loss.backward()

    # 动态学习率调整
    current_learning_rate = cosine_decay(
        batch_index,
        warmup_steps,
        total_steps,
        max_lr,
        min_lr
    )

    for param_group in optimizer.param_groups:
        param_group['lr'] = current_learning_rate

    # 梯度累积和权重更新
    is_accumulation_step = (batch_index + 1) % gradient_accumulation_steps == 0
    is_final_batch = (batch_index + 1) == total_batches

    if is_accumulation_step or is_final_batch:
        optimizer.step()  # 更新权重
        optimizer.zero_grad()  # 清空梯度

    ## ==================== 训练指标记录 ====================

    # 记录各项训练指标（detach避免梯度追踪）
    training_losses.append(
        batch_average_loss.detach().item() * gradient_accumulation_steps)
    preferred_log_probabilities.append(
        torch.nanmean(preferred_log_prob.detach()).item())
    rejected_log_probabilities.append(
        torch.nanmean(rejected_log_prob.detach()).item())
    preferred_rewards.append(
        torch.nanmean(preferred_implicit_reward.detach()).item())
    rejected_rewards.append(torch.nanmean(
        rejected_implicit_reward.detach()).item())
    reward_margins.append(
        torch.nanmean(reward_margin.detach()).item())


model.save_pretrained('./gpt-sft-dpo')
tokenizer.save_pretrained('./gpt-sft-dpo')

