import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer,DataCollatorForLanguageModeling,pipeline,set_seed


pretrained_model_path = "./gpt2-chinese-cluecorpussmall"
dataset = load_dataset("csv", data_files="online_shopping_10_cats.csv")

ds_train = dataset["train"]
#将评论少于1024个字的过滤出来
ds_train = ds_train.filter(lambda x: x["review"] is not None and 20 < len(x["review"]) < 1024)

tokenizer = AutoTokenizer.from_pretrained(pretrained_model_path)
model = AutoModelForCausalLM.from_pretrained(pretrained_model_path)

# 对数据进行分词(只分词review)
def tokenize(batch):
    return tokenizer(batch["review"])

map_kwargs = {
    "batched": True,
    "batch_size": 512,
    "remove_columns": ["cat","lobed","review"],
}

tokenized_dataset_train = ds_train.map(tokenize,**map_kwargs)
# 设置成torch数据格式
tokenized_dataset_train.set_format(type = "torch")
# 将eos_token设置为pad_token
tokenizer.eos_token = tokenizer.pad_token

#将数据整理成预测下一个token的格式
data_collator = DataCollatorForLanguageModeling(
    tokenizer,
    mlm = False#将数据整理成预测下一个token的格式
)

dataloader_params = {
    "batch_size": 2,
    "collate_fn": data_collator
}

train_dataloader = DataLoader(tokenized_dataset_train, **dataloader_params)
num_epochs = 1
device = torch.device("cuda")
model.to(device)
optimizer = torch.optim.AdamW(model.parameters(),lr = 5e-5)


for epoch in range(num_epochs):
    model.train()
    for i, batch in enumerate(train_dataloader):
        batch = batch.to(device)
        outputs = model(**batch)
        loss = outputs.loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i % 10 == 0:
            print(f"Epoch: {epoch}, Step: {i}, Loss: {loss.item()}")

model.save_pretrained("./gpt2-sft")
tokenizer.save_pretrained("./gpt2-sft")
















