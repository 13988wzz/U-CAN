
import torch                #这是PyTorch的核心库，提供了张量操作、自动梯度计算等功能。
import torch.nn as nn       #这个模块包含了构建神经网络所需的类和函数，如层（Layer）、损失函数等。
import torch.optim as optim #这个模块提供了多种优化算法，用于训练模型时更新网络参数。
import random               #Python的标准库，用于生成随机数，常用于数据打乱、随机选择等。
import pandas as pd         #这是一个数据分析库，提供了DataFrame对象和一系列数据分析工具。
import numpy as np          #这是一个科学计算库，提供了大量的数学函数和对多维数组的支持。



# 打开文件
#从一个文本文件中读取用户行为数据，并将其存储在Python的数据结构中
with open('C:/Users/Mr.H/Desktop/test_dataset/合成数据集/synthetic.txt', 'r') as file:
    next(file) #跳过文件第一行，这行通常用于标题或者注释
    user_data = {}  # 用于存储每个用户的数据
    user_ids = set()  # 使用集合来存储不重复的user_id
    user_time_item_data = []  #存储包含用户ID、时间戳、会话长度和会话中的物品列表的元组。

    for line in file:   #读文件
        # 去掉每行两端的空格和换行符
        line = line.strip()

        # 使用逗号分隔每行数据
        row = line.split(',')

        # 提取user_id
        user_id = int(row[0])  #转换成整数
        time = int(row[1])     
        session_length = int(row[2])  #提取时间戳time和会话长度并转换成整数
        session_items = [int(item) for item in row[3:]]   #提取会话中物品列表
        user_time_item_data.append([user_id, time, session_length, session_items])  #把以上四个列表作为元祖添加到当前列表



        # 将user_id添加到集合中，由于集合自动处理重复项，所以每个用户ID只出现一次
        user_ids.add(user_id)

        # 如果user_id不在user_data中，创建一个新用户的数据列表
        if user_id not in user_data:
            user_data[user_id] = []

        # 提取time和session_items，将它们作为元组添加到用户的数据列表中
        session_items = [int(item) for item in row[3:]]
        user_data[user_id].extend(session_items)


# 将集合转换为列表(user_id的列表)------无序变成有序
user_id_list = list(user_ids)

df = pd.DataFrame(user_time_item_data, columns=["user_id", "time", "session_length", "session_items"])

# 打印DataFrame
#print(df)
#print(user_data)


# 按user_id分组并计算session_length的总和
result = df.groupby('user_id')['session_length'].sum().reset_index()
# 计算每个用户的平均购买数量
result['average_purchase'] = result['session_length'] / 100
# 打印每个用户的平均购买数量
user_feature = pd.DataFrame(result)



# 根据 average_purchase 和 session_length 降序排列用户
sorted_users_by_purchase = user_feature.sort_values(by=['average_purchase'], ascending=False)
sorted_users_by_session = user_feature.sort_values(by=['session_length'], ascending=False)

# 初始化变量
selected_users_and_value = []
selected_users = []


# 选择排名最高的两个用户，确保它们不同
for _, row in sorted_users_by_purchase.iterrows():
    user_id = row['user_id']
    if len(selected_users_and_value) >= 50:
        break
    if user_id not in [user[0] for user in selected_users_and_value]:
        selected_users_and_value.append((int(user_id), row['average_purchase']))

for _, row in sorted_users_by_session.iterrows():
    user_id = row['user_id']
    if len(selected_users_and_value) >= 100:
        break
    if user_id not in [user[0] for user in selected_users_and_value]:
        selected_users_and_value.append((int(user_id), row['session_length']))

# 输出选出的用户
for user_id, value in selected_users_and_value:
    selected_users.append(user_id)


user_data_list=[]
for num in selected_users:
    items = user_data[num]
    user_sel_data = {"user_id": num, "items": items}
    user_data_list.append(user_sel_data)
#print('user_data_list:',user_data_list)

################################################################################


# 创建神经网络模型
def create_model(input_size, hidden_size, output_size):
    model = nn.Sequential(
        nn.Linear(input_size, hidden_size),# 输入大小根据历史长度调整
        #nn.ReLU(),
        nn.Linear(hidden_size,1),
        nn.ReLU(),
    )
    return model

# 训练和评估模型
def train_and_evaluate(model, user_items, optimizer, criterion, epochs=30):

    user_items_tensor = torch.LongTensor(user_items)
    user_items_history = user_items_tensor[-history_length-1:-1]

    target_true = user_items_tensor[-1].view(1,1)
    target_false = torch.randn(history_length-1,1)
    target = torch.cat((target_true, target_false),dim=0)
    target = target.float()
    target[0] = 1.0

    for epoch in range(epochs):
        optimizer.zero_grad()
        items_embeddings = embedding_layer(user_items_history)
        outputs = model(items_embeddings)
        loss = criterion(outputs, target)
        loss.backward()
        optimizer.step()

    return loss.item()

# 随机搜索算法
def random_search(history_lengths, num_iterations=100):
    best_model = None
    best_performance = float('inf')
    best_history_length = None

    for _ in range(num_iterations):
        global history_length
        history_length = random.choice(history_lengths)

        model = create_model(input_size, hidden_size, output_size)
        optimizer = optim.SGD(model.parameters(), lr=0.1)
        criterion = nn.BCEWithLogitsLoss()

        performance = train_and_evaluate(model, user_items, optimizer, criterion)


        if performance < best_performance:
            best_model = model
            best_performance = performance
            best_history_length = history_length

    return best_model, best_performance, best_history_length

# 基于提供的数据集构建输入数据和目标数据
best_history_lengths = []

for user_data in user_data_list:
    user_id = user_data['user_id']
    user_items = user_data['items']
    history_lengths = [100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380, 400]  # 历史长度的搜索空间

    ############################################ 定义嵌入层
    vocab_size = 2500  # 假设词汇表大小为2000，你可以根据实际情况调整
    input_size = 128
    hidden_size = 64
    output_size = 1
    embedding_dim = 128  # 嵌入维度，你可以根据需要调整
    embedding_layer = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embedding_dim)

    best_model, best_performance, best_history_length = random_search(history_lengths, num_iterations=30)

    # print("user_id:",user_id)
    # print("user_items:", user_items)
    print("Best Performance:", best_performance)
    print("Best History Length:", best_history_length)

    best_history_lengths.append(best_history_length)

# 计算平均值
average_history_length = int(sum(best_history_lengths) / len(best_history_lengths))
# print("Average Best History Length:", average_history_length)

user_id = selected_users[0]
filtered_df = df[df["user_id"] == user_id]
# print(filtered_df)
length = 1
average_history_length += 1
# print("Average Best History Length:", average_history_length)

while (average_history_length > 0):
    average_history_length = average_history_length - filtered_df['session_length'].iloc[-length]
    length = length + 1
length_final = length - 1
print("最终长度为：", length_final)





