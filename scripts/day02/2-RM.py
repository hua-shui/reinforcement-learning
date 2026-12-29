import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding,AutoModelForCausalLM, AutoTokenizer,DataCollatorForLanguageModeling,pipeline,set_seed
from torch import nn

model_path = "./gpt2-chinese-cluecorpussmall"
tokenizer = AutoTokenizer.from_pretrained(model_path)
tokenizer.eos_token = tokenizer.pad_token
REWORD_TOKEN_ID = tokenizer.eos_token

ds = load_dataset("csv",data_files="online_shopping_10_cats.csv")
ds_train = ds["train"]
ds_train = ds_train.filter(lambda x: x["review"] is not None and 20 < len(x["review"]) < 1024)

def tokenize(batch):
    #提取出文本内容
    outputs = tokenizer(batch["review"])
    #每条数据一个评分,初始化为 0
    outputs["score"] = [0] * len(outputs["input_ids"])
    #对每条数据的最后的reward_token 进行评分
    outputs["score_index"] = [0] * len(outputs["input_ids"])
    for i in range(len(outputs["input_ids"])):
        #第 i 条数据的末尾添加一个eos_token作为reward_token
        outputs["input_ids"][i].append(REWORD_TOKEN_ID)
        #reward_token的掩码设置为1
        outputs["attention_mask"][i].append(1)
        #正向情感文本评分为1,负向情感评分为0
        outputs["score"][i] = float(batch["label"][i])
        #对reward_token进行评分,索引为reward_token的索引
        outputs["score_index"][i] = len(outputs["input_ids"][i]) - 1
    return outputs

map_kwargs = {
    "batched": True,
    "batch_size": 512,
    "remove_columns": ["review", "label","cat"],
}

tokenized_dataset_train = ds_train.map(tokenize,**map_kwargs)
tokenized_dataset_train.set_format(type = "torch")

class RewardModel(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.llm = AutoModelForCausalLM.from_pretrained(model_name)
        self.reward_head = nn.Linear(self.llm.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        transformer_outputs = self.llm.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            #输出所有隐藏层的数据
            output_hidden_states=True)
        #提取最后一层隐藏层
        last_hidden_state = transformer_outputs.hidden_states[-1]
        reward = self.reward_head(last_hidden_state).squeeze(-1)
        #(N,L)
        return torch.sigmoid(reward)

model = RewardModel(model_path)

data_collator = DataCollatorWithPadding(tokenizer)

dataloader_params = {
    "batch_size": 16,
    "shuffle": True,
    "collate_fn": data_collator,
}
train_dataloader = DataLoader(
    tokenized_dataset_train,
    **dataloader_params
)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)
#二分类交叉熵损失
criterion = nn.BCELoss()
num_epochs = 1
model.to(device)

for epoch in range(num_epochs):
    model.train()
    for i, batch in enumerate(train_dataloader):
        inputs = batch.to(device)
        model_inputs = {
            "inputs": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
        }
        scores = model(**model_inputs)
        batch_indices = torch.arange(scores.shape[0])
        score = scores[batch_indices, inputs["score_index"]]
        target = inputs['score']
        loss = criterion(score, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch}, Step {i}, Loss: {loss.item()}")

torch.save(model.state_dict(), f"reward_model.pt")







