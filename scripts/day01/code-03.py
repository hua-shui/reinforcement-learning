import gym
import random
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib import rc
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

class PolicyNet(nn.Module):
    def __init__(self, action_size):
        super(PolicyNet, self).__init__()
        self.l1 = nn.Linear(4, 128)
        self.l2 = nn.Linear(128, action_size)

    def forward(self, x):
        x = F.relu(self.l1(x))
        x = F.softmax(self.l2(x),dim=1)
        return x #输出x: 想左推，向右推的概率

class ValueNet(nn.Module):
    def __init__(self):
        super(ValueNet, self).__init__()
        self.l1 = nn.Linear(4, 128)
        self.l2 = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.l1(x))
        x = self.l2(x)
        return x

# TODO: Actor-Critic算法
class Agent:
    def __init__(self):
        self.gamma = 0.99 # 折扣因子
        self.lr_pi = 0.0002 # 学习率
        self.lr_v = 0.0005 # 学习率
        self.action_size = 2 #两个动作
        self.pi = PolicyNet(self.action_size) # 策略网络
        self.v = ValueNet()
        self.optimizer_pi = optim.Adam(self.pi.parameters(), lr=self.lr_pi)#优化器
        self.optimizer_v = optim.Adam(self.v.parameters(), lr=self.lr_v)#优化器

    def get_action(self,state):
        """
        根据当前状态获取动作和动作的概率
        """
        #将state转为torch张量，unsqueeze(0)增加一个维度，使state的形状为(1,4)，经过策略网络pi，得到 probs: 想左推，向右推的概率(1, 2)
        #squeeze(0)减少一个维度，使probs的形状为(2,)
        # probs: 想左推，向右推的概率
        probs = self.pi(torch.tensor(state).unsqueeze(0)).squeeze(0)
        # 根据probs创建一个二项分布
        m = Categorical(probs)
        # 使用二项分布采样一个动作
        action = m.sample().item()
        # 返回动作和动作的概率
        return action,probs

    def collect_trajectory(self,env):
        """
        收集一条轨迹，返回状态、动作、奖励, 下一个状态, 是否done
        """
        state = env.reset()
        states,actions,rewards,next_states,dones = [],[],[],[],[]
        done = False

        while not done:
            # 根据当前状态获取动作和动作的概率
            action,_ = self.get_action(state)
            next_state, reward, done, truncated, _ = env.step(action)
            done = done or truncated
            next_states.append(next_state)
            dones.append(done)
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            state = next_state
        return states, actions, rewards, next_states, dones

    def update(self,trajectory: tuple):
        """
        更新策略网络
        """
        states, actions, rewards, next_states, dones = trajectory
        #[S_0,S_1,S_2,...,S_T-1]
        states = torch.tensor(states)
        #[[A_0],[A_1],[A_2],...[A_(T-1)]]
        actions = torch.tensor(actions).view(-1,1)
        #[[R_0],[R_1],[R_2],...[R_(T-1)]]
        rewards = torch.tensor(rewards).view(-1,1)
        #[S_1,S_2,S_3,...,S_T]
        next_states = torch.tensor(next_states)
        #[[done_1],[done_2],[done_3],...[done_T]]
        dones = torch.tensor(dones,dtype=torch.float).view(-1,1)
        v = self.v(states)#[V(S_0),V(S_1),V(S_2),...V(S_T-1)]
        td_target = rewards + self.gamma * self.v(next_states) * (1 - dones)
        #价值网络的损失
        loss_v = F.mse_loss(v, td_target.detach())

        action_probs = self.pi(states).gather(1, actions)
        loss_pi = -\
            torch.sum(torch.log(action_probs) * (td_target - v).detach())

        self.optimizer_v.zero_grad()
        self.optimizer_pi.zero_grad()
        loss_v.backward()
        loss_pi.backward()
        self.optimizer_v.step()
        self.optimizer_pi.step()

if __name__ == '__main__':
    env = gym.make('CartPole-v1')
    agent = Agent()
    state = env.reset()

    for episode in range(1000):
        states, actions, rewards, next_states, dones = agent.collect_trajectory(env)
        agent.update((states, actions, rewards, next_states, dones))


