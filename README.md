# NeurIPS 2025 FANS: A Flatness-Aware Network Structure for Generalization in Offline Reinforcement Learning
# RUN FANS

### Clarification on Eq. (4): Ensemble Aggregation

We would like to clarify a subtle implementation detail regarding the ensemble aggregation in Eq. (4). The paper presents the **mean** of the critic predictions as a general ensemble aggregation scheme, while the implementation used in our experiments adopts the **minimum** across critics as a more conservative variant:

$$
Q_{\mathrm{ensemble}}(s,a)=\min_{m\in\{1,\ldots,M\}}Q^{(m)}(s,a).
$$

Both aggregation strategies are reasonable and emphasize different properties. **Mean aggregation** reduces the variance of individual critic estimates and provides a smoother ensemble value, whereas **min aggregation** offers stronger control over overestimation, particularly for uncertain or out-of-distribution actions, though it may introduce additional conservatism.

To reproduce the experimental results reported in the paper, readers should follow the released code and use `min` aggregation. More generally, users may choose between `mean` and `min` according to the task characteristics, the ensemble size, and empirical validation.

We thank **Steven Ta (Princeton University)** for bringing this detail to our attention.


```bash
Please run td3_fans.py in offline
```
All of the baseline algorithms come from the code library $\mathcal{CORL}$: https://github.com/tinkoff-ai/CORL. All experiments run on a server equipped with an Intel® Xeon® Gold 6254 CPU @ 3.10GHz and NVIDIA GeForce RTX 3090 GPU.

## Getting started

```bash
git clone https://github.com/tinkoff-ai/CORL.git && cd CORL
pip install -r requirements/requirements_dev.txt

# alternatively, you could use docker
docker build -t <image_name> .
docker run --gpus=all -it --rm --name <container_name> <image_name>
```
