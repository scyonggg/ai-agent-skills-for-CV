# cv-analysis skill

## 사용 예시

```
Role: You are an expert in Computer Vision.

Context: I am solving a fine-grained image classification task, but the model is currently confusing two visually similar classes. To figure out how the model interprets the images and makes its decisions, I need to perform a feature-level analysis on my custom dataset.

Task: Please generate code to accomplish the following steps in order:

1. Load the image dataset located in the @images/ directory.

2. Create a DataLoader for the dataset.

3. Load the DINOv2, DINOv3 and pretrained custom models using their respective checkpoints located in the @ckpts/ directory.

4. Write inference code to extract features from the images using both pretrained models.

5. Analyze the extracted feature maps using the /cv-analysis skill.

Instructions: Before you start planning or generating any code, carefully review these requirements. If you have any questions or if anything is unclear, you must ask me first. Do not start planning until you 100% understand the entire instruction.
```

## 사용 팁

- `/cv-analysis` : `.claude/skills/cv-analysis/SKILL.md` 를 읽어와서 문서의 설명에 따라 동작
- "Plan 모드로 실행하되, 모르는 것이나 내 결정이 필요한 사항이 있으면 꼭 물어봐라. 100% 완벽하게 이해한 다음에 planning을 시작해라" 라고 해주면 plan을 더 잘 세우는 경향을 보임.
