# Checkpoint 3

Projeto de treinamento de uma rede neural convolucional utilizando a arquitetura ResNet18 adaptada para classificar imagens do dataset CIFAR-10

---

## Grupo
* Gabriel Ciziks - RM98215
* Victor Nuzzi - RM98209 
* Lucca Sabatini - RM98169 
* Cassio Valezzi - RM551059

---

## Estrutura

* `train.py`: Script contendo a arquitetura da ResNet18, carregamento do dataset CIFAR-10, loop de treinamento com validação e salvamento do melhor modelo.
* `main.py`: Script da API utilizando FastAPI que carrega os pesos salvos do modelo e inicia uma interface HTML para upload e classificação de imagens.
* `modelo_checkpoint3.pth`: Arquivo de pesos gerado após o treinamento do modelo (necessário para rodar a API).

---

## Execução

### 1. Instalar as dependências
Certifique-se de ter o Python instalado e execute o comando abaixo para instalar as bibliotecas necessárias:
```bash
pip install -r requirements.txt
```

### 2. Rodar o arquivo do fastapi
```bash
python main.py
```