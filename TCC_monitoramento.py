import os
import json
import time
import cv2
import numpy as np
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from ultralytics import YOLO


import torch
import torchvision.models as models
import torchvision.transforms as transforms



BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DB_PATH = os.path.join(BASE_DIR, 'TCC_Dados.json')
PASTA_RECORTES = os.path.join(BASE_DIR, 'recortes')

COOLDOWN_SAIDA_SEGUNDOS = 30   
TEMPO_MEMORIA_FOLHAS = 10   
DISTANCIA_MAX_CENTROIDE = 150  
LIMIAR_SIMILARIDADE_DEEP = 0.72  

MARGEM_BORDA_TELA = 0          
MIN_AREA_VEICULO = 3000    
MARGEM_RECORTE = 50     

poligono_estacionamento = np.array([
    [0, 1080],    # Canto Inferior Esquerdo
    [930, 260],   # Canto Superior Esquerdo (Fundo do estacionamento)
    [1400, 270],  # Canto Superior Direito (Muro)
    [1180, 1080]  # Canto Inferior Direito
], np.int32)

os.makedirs(PASTA_RECORTES, exist_ok=True)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Sistema rodando")

modelo_yolo = YOLO('yolo11n.pt')

# Inicialização do Extrator de Características Deep (MobileNetV3) na GPU
pesos_reid = models.MobileNet_V3_Large_Weights.DEFAULT
modelo_base = models.mobilenet_v3_large(weights=pesos_reid)
modelo_base.eval()

modelo_extractor = torch.nn.Sequential(*(list(modelo_base.children())[:-1])).to(device)



transformar_imagem = transforms.Compose([
    transforms.ToPILImage(),

    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Configurações de E-mail
EMAIL_REMETENTE = "jpbnsilva@gmail.com"
SENHA_APP_GOOGLE = "**** **** **** ****"  
EMAIL_DESTINATARIO = "jpbnsilva@gmail.com"



# FUNÇÕES AUXILIARES E EXTRAÇÃO DEv VETORES
def enviar_email_alerta(imagem_path, ID_banco, total_aparicoes, tipo_veiculo):
    try:
        msg = MIMEMultipart()
        msg['From'] = EMAIL_REMETENTE
        msg['To'] = EMAIL_DESTINATARIO
        msg['Subject'] = f" ALERTA TCC: {tipo_veiculo.upper()} Recorrente Identificado ({ID_banco})"
        corpo_texto = f" Veículo   suspeito detectado.\n ID:   {ID_banco} |  Tipo: {tipo_veiculo} | Aparições: {total_aparicoes}\n"

        msg.attach(MIMEText(corpo_texto, 'plain'))

        with open(imagem_path, 'rb') as f:
            msg.attach(MIMEImage(f.read(), name=os.path.basename(imagem_path)))
        servidor = smtplib.SMTP('smtp.gmail.com', 587)
        servidor.starttls()

        servidor.login(EMAIL_REMETENTE, SENHA_APP_GOOGLE)
        servidor.sendmail(EMAIL_REMETENTE, EMAIL_DESTINATARIO, msg.as_string())
        servidor.quit()

        print(f"E-mail disparado para {ID_banco}!")
    except Exception as e:
        print(f" Erro e-mail: {e}")


def carregar_banco():
    return json.load(open(DB_PATH, 'r')) if os.path.exists(DB_PATH) else {}



def salvar_banco(db):
    json.dump(db, open(DB_PATH, 'w'), indent=4)


def calcular_distancia(p1, p2):
    return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def extrair_embedding_deep(crop_veiculo):
    try:
        tensor_img = transformar_imagem(crop_veiculo).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = modelo_extractor(tensor_img)

            embedding = torch.flatten(embedding, 1).cpu().numpy()[0]
        return embedding.tolist()
    except Exception as e:
        return None




def calcular_similaridade_cosseno(emb1, emb2):
    if emb1 is None or emb2 is None: return 0
    v1, v2 = np.array(emb1), np.array(emb2)
    return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))



def buscar_match_deep_banco(embedding_atual, banco_dados):
    """ Varre a GALERIA de cada veículo para encontrar correspondência multi-ângulo """
    if embedding_atual is None: return None
    melhor_id, maior_similaridade = None, 0
    
    for id_reg, dados in banco_dados.items():
        embeddings_salvos = dados.get('deep_embeddings', [])
        



        for emb_salvo in embeddings_salvos:
            similaridade = calcular_similaridade_cosseno(embedding_atual, emb_salvo)
            if similaridade >= LIMIAR_SIMILARIDADE_DEEP and similaridade > maior_similaridade:
                maior_similaridade = similaridade

                melhor_id = id_reg
                
    if melhor_id:
        print(f"Carro Re-Identificado com {maior_similaridade*100:.2f}% de certeza!")
    return melhor_id


#  LOOP DE PROCESSAMENTO EM TEMPO REAL
banco_dados = carregar_banco()
mapa_ids_ativos = {}      
historico_posicoes = {}   
ultimo_visto_banco = {}   

cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    
    inicio = time.time()
    frame_limpo = frame.copy()
    banco_modificado = False 
    tempo_atual = time.time()
    ids_yolo_este_frame = set()
    h_f, w_f, _ = frame.shape

    
    resultados = modelo_yolo.track(frame, persist=True, classes=[2], verbose=False, 
                                   tracker="botsort.yaml", imgsz=1280, conf=0.50, iou=0.30, device=device.type)
    
    tempo_inferencia_ms = resultados[0].speed['inference']


    if resultados[0].boxes.id is not None:
        for box, track_id, cls_id in zip(resultados[0].boxes.xyxy.cpu().numpy(), resultados[0].boxes.id.cpu().numpy(), resultados[0].boxes.cls.cpu().numpy()):
            x1, y1, x2, y2 = map(int, box)
            
            area_atual = (x2 - x1) * (y2 - y1)
            if area_atual < MIN_AREA_VEICULO:
                continue
                
            id_yolo = str(int(track_id))
            ids_yolo_este_frame.add(id_yolo)
            
            label_classe = "Carro"

            centro_atual = ((x1 + x2) // 2, (y1 + y2) // 2)

            # Verifica se o centro do carro está dentro da Cerca Virtual. Se não estiver, ignore!
            if cv2.pointPolygonTest(poligono_estacionamento, centro_atual, False) < 0:
                continue
            
            
            x1_c = max(0, x1 - MARGEM_RECORTE)
            y1_c = max(0, y1 - MARGEM_RECORTE)

            x2_c = min(w_f, x2 + MARGEM_RECORTE)
            y2_c = min(h_f, y2 + MARGEM_RECORTE)



            crop_veiculo = frame_limpo[y1_c:y2_c, x1_c:x2_c]
            if crop_veiculo.size == 0: continue

            if id_yolo not in mapa_ids_ativos:
                id_recuperado = None
                embedding_atual = extrair_embedding_deep(crop_veiculo)


                
                # TENTATIVA: Memória Espacial Dinâmica
                for reg_id, dados_pos in historico_posicoes.items():
                    if reg_id in mapa_ids_ativos.values(): continue
                    tempo_decorrido = tempo_atual - dados_pos['tempo']
                    
                    if tempo_decorrido < TEMPO_MEMORIA_FOLHAS:
                        distancia_pixels = calcular_distancia(centro_atual, dados_pos['centro'])
                        
                        if distancia_pixels < DISTANCIA_MAX_CENTROIDE:
                            id_recuperado = reg_id
                            break
                        elif tempo_decorrido <= 4.0 and distancia_pixels < 350:
                            if embedding_atual:
                                for emb_salvo in banco_dados[reg_id].get('deep_embeddings', []):
                                    if calcular_similaridade_cosseno(embedding_atual, emb_salvo) >= LIMIAR_SIMILARIDADE_DEEP:
                                        id_recuperado = reg_id
                                        break
                                if id_recuperado: break


                
                if id_recuperado:
                    mapa_ids_ativos[id_yolo] = id_recuperado
                else:
                    # 2️ TENTATIVA: Busca Global(Galeria Multi-Ângulo)

                    id_banco_encontrado = buscar_match_deep_banco(embedding_atual, banco_dados)

                    if id_banco_encontrado:
                        tempo_sumido = tempo_atual - ultimo_visto_banco.get(id_banco_encontrado, 0)

                        
                        
                        if tempo_sumido > COOLDOWN_SAIDA_SEGUNDOS:
                            if not banco_dados[id_banco_encontrado].get('alerta_enviado', False):
                                banco_dados[id_banco_encontrado]['total_aparicoes'] += 1
                                banco_modificado = True

                                if banco_dados[id_banco_encontrado]['total_aparicoes'] >= 3:
                                    enviar_email_alerta(banco_dados[id_banco_encontrado]['caminho_recorte'], id_banco_encontrado, 3, label_classe)
                                    banco_dados[id_banco_encontrado]['alerta_enviado'] = True
                        
                        mapa_ids_ativos[id_yolo] = id_banco_encontrado
                    else:
                        # Instancia registro novo e salva a primeira foto físico

                        novo_id_banco = f"REG_{int(time.time())}_{id_yolo}"
                        caminho_print = os.path.join(PASTA_RECORTES, f"{novo_id_banco}.jpg")
                        
                        cv2.imwrite(caminho_print, crop_veiculo)
                        
                        banco_dados[novo_id_banco] = {
                            'classe': label_classe, 
                            'total_aparicoes': 1, 
                            
                            'caminho_recorte': caminho_print, 
                            'alerta_enviado': False,
                            'area_do_print': area_atual,
                            'deep_embeddings': [embedding_atual] if embedding_atual else [] 
                        }


                        banco_modificado = True
                        mapa_ids_ativos[id_yolo] = novo_id_banco

           
            #  UPGRADE DE QUALIDADE DA FOTO E INGESTÃO NA GALERIA DE ÂNGULOS
            id_banco_atual = mapa_ids_ativos[id_yolo]
            ultimo_visto_banco[id_banco_atual] = tempo_atual
            historico_posicoes[id_banco_atual] = {'centro': centro_atual, 'tempo': tempo_atual}           

            # Atualiza o arquivo físico .jpg se o veículo chegar mais perto (área maior)
            area_salva = banco_dados[id_banco_atual].get('area_do_print', 0)
            if area_atual > area_salva:
                cv2.imwrite(banco_dados[id_banco_atual]['caminho_recorte'], crop_veiculo)
                banco_dados[id_banco_atual]['area_do_print'] = area_atual
                banco_modificado = True

            # Alimenta o dicionário com novos perfis visuais (Frente/Traseira/Lado)
            embedding_novo_angulo = extrair_embedding_deep(crop_veiculo)
            if embedding_novo_angulo:
                angulo_ja_mapeado = False

                for emb_salvo in banco_dados[id_banco_atual].get('deep_embeddings', []):
                    if calcular_similaridade_cosseno(embedding_novo_angulo, emb_salvo) > 0.88:
                        angulo_ja_mapeado = True
                        break
                


                if not angulo_ja_mapeado:
                    banco_dados[id_banco_atual]['deep_embeddings'].append(embedding_novo_angulo)
                    if len(banco_dados[id_banco_atual]['deep_embeddings']) > 5:
                        banco_dados[id_banco_atual]['deep_embeddings'].pop(0) 
                    banco_modificado = True
                    print(f" Nova perspectiva adicionada ao histórico do veículo {id_banco_atual}!")

            

            dados = banco_dados[id_banco_atual]
            cor_caixa = (0, 0, 255) if dados.get('alerta_enviado') else ((0, 255, 255) if dados.get('total_aparicoes', 1) == 2 else (0, 255, 0))
            cv2.rectangle(frame, (x1, y1), (x2, y2), cor_caixa, 2)
            cv2.putText(frame, f"{id_banco_atual} ({dados.get('total_aparicoes', 1)}x)", (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, cor_caixa, 1)




    mapa_ids_ativos = {k: v for k, v in mapa_ids_ativos.items() if k in ids_yolo_este_frame}
    if banco_modificado: salvar_banco(banco_dados)
    
    # Desenha a Cerca Virtual (Azul) na tela para o usuario visualizar a barreira
    cv2.polylines(frame, [poligono_estacionamento], isClosed=True, color=(255, 0, 0), thickness=2)

    cv2.putText(frame, f"FPS: {int(1 / (time.time() - inicio))}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
    cv2.putText(frame, f"IA Infer.: {tempo_inferencia_ms:.1f} ms", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imshow("Monitoramento  - Finalizado ", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break



cap.release()
cv2.destroyAllWindows()