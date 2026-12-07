
from bayes import estimate_network, infer
from data import load_dataset

train, _, features, labels = load_dataset()

bn = estimate_network(train, features, labels)

evidence = {
    "E_201": 1,
    "E_123": 0
}

posterior, z, trace = infer(bn, "Disease", evidence)

assert abs(sum(p for _, p in posterior) - 1) < 1e-12
assert len(trace) == 14

print("输入证据：咳嗽=是，COPD史=否")
print("\n疾病诊断结果：")

for label, p in posterior:
    print(f"{labels[label]}：{p:.2%}")

print("\n归一化分母：", z)
print("消元次数：", len(trace))
print("概率总和：", sum(p for _, p in posterior))

print("\n贝叶斯网络推理测试通过！")
