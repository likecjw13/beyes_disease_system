
from data import load_dataset
from bayes import estimate_network, infer


def main():

    train, test, features, labels = load_dataset()

    bn = estimate_network(train, features, labels)

    correct = 0

    confusion = {
        actual: {predicted: 0 for predicted in labels}
        for actual in labels
    }

    print("正在评估贝叶斯网络模型...")

    for row in test:

        evidence = {
            key: row["x"][key]
            for key in features
        }

        posterior, _, _ = infer(
            bn, "Disease", evidence
        )

        predicted = posterior[0][0]
        actual = row["label"]

        confusion[actual][predicted] += 1

        if predicted == actual:
            correct += 1

    accuracy = correct / len(test)

    print("\n========== 模型评估结果 ==========")
    print("训练集数量：", len(train))
    print("测试集数量：", len(test))
    print("正确预测数量：", correct)
    print("错误预测数量：", len(test) - correct)
    print(f"模型准确率：{accuracy:.2%}")

    print("\n========== 混淆矩阵 ==========")

    keys = list(labels)

    print(f"{'Actual':<10}", end="")

    for key in keys:
        print(f"{key:>8}", end="")

    print()

    for actual in keys:

        print(f"{actual:<10}", end="")

        for predicted in keys:
            print(
                f"{confusion[actual][predicted]:>8}",
                end=""
            )

        print()

    print("\n疾病类别对应关系：")

    for key, name in labels.items():
        print(f"{key}: {name}")

    print("\n贝叶斯网络模型评估完成！")


if __name__ == "__main__":
    main()
