# Pronóstico de demanda en bioterios mediante aprendizaje automático

Código y resultados del Trabajo de Grado *Pronóstico de demanda en bioterios mediante aprendizaje automático: límites predictivos e implicancias en la planificación de la producción*. Facultad Politécnica, Universidad Nacional de Asunción, 2026.

Autores: Fabrizio José Ruiz Diaz Benitez y Juan José Delvalle Santacruz. Tutora: Lic. Romina Rojas Moreno.

## 1. Datos originales

Los datos del bioterio BMC son públicos y los distribuye su autora en <https://github.com/eloiza-dias/Dataset_BMC>. Este repositorio **no los copia**, porque contienen nombres y correos de solicitantes. Se usó la versión `4f9ca79` (15 de julio de 2022):

```bash
git clone https://github.com/eloiza-dias/Dataset_BMC
cd Dataset_BMC && git checkout 4f9ca79
```

Archivos necesarios, en la misma carpeta (`BASE`):

| Archivo | Uso |
|---|---|
| `est_est_log_2019-06-18.csv` | Movimientos de stock (cuadernos 01 y 04) |
| `pedido_2019-06-18.csv` | Pedidos (cuadernos 01 y 04) |
| `est_est_2019-06-18.csv` | Existencias al 18/06/2019 (cuaderno 04, opcional) |

## 2. Orden de ejecución

1. `notebooks/01_Preentrenamiento_BMC.ipynb`: limpieza, definición de la demanda, validación cruzada, modelos, escenario contrafactual y alerta.
2. `notebooks/04_Figuras_y_tablas_del_libro.ipynb`: figuras y tablas del libro. Lee los resultados del 01.
3. `notebooks/03_Ajuste_fino_FCQ.ipynb`: experimento complementario con la FCQ (apéndice D). Necesita `fcq_panel.csv`, que no se publica: los registros pertenecen al bioterio de la FCQ.

En Google Colab, `BASE` es `/content/drive/My Drive/BCM`: cambiarla en la sección 1 si los archivos están en otra carpeta. Fuera de Colab, instalar `requirements.txt` e indicar la carpeta con la variable de entorno `BASE_LOCAL`:

```bash
pip install -r requirements.txt
BASE_LOCAL=ruta/a/los/csv jupyter notebook
```

La semilla es 42. Con otras versiones de XGBoost, LightGBM o CatBoost los resultados cambian.

## 3. Contenido

| Carpeta | Contenido |
|---|---|
| `notebooks/` | Cuadernos ejecutados, con sus salidas |
| `datos/panel_mensual_bmc.csv` | Panel mensual por cepa (314 cepa-mes). `demanda_real`: demanda observada; `demanda_ext`: animales pedidos (no se suma) |
| `resultados/predicciones/` | Demanda y pronóstico de cada modelo por cepa-mes, en la prueba y en la validación cruzada |
| `resultados/tablas_modelo/`, `resultados/tablas_libro/` | Tablas en CSV, con todos los decimales |
| `resultados/figuras/` | Figuras en PNG |

## 4. Configuración

Los parámetros se fijan en la sección 1 del cuaderno 01.

| Parámetro | Valor |
|---|---|
| Semilla | 42 |
| Corte temporal | Percentil 75 de las fechas del panel (enero de 2018); robustez con 65 y 85 |
| Cepas modeladas | Las 4 con más meses con demanda antes del corte |
| Winsorización del objetivo | Percentil 99 por cepa, solo con los meses de ajuste |
| Validación cruzada | 5 pliegues de meses completos, ventana creciente |
| Pesos del ensamble | XGBoost 0,3; LightGBM 0,3; CatBoost 0,4 |
| Pérdida de Huber | 10 animales |
| Ajuste por cepa | Contracción k = 10 |
| Hiperparámetros elegidos | `resultados/tablas_modelo/tabla06b_hiperparametros.csv` |
| Márgenes del escenario | 5 %, 10 % y 15 % |

## 5. Resultado principal

Prueba de febrero de 2018 a mayo de 2019, 4 cepas, 63 cepa-mes:

| Modelo | R² | MAE | WAPE | Sesgo |
|---|---|---|---|---|
| Media móvil de 3 meses | 0,026 | 30,59 | 85,8 % | −11,3 % |
| LightGBM | 0,082 | 28,21 | 79,1 % | −17,1 % |
| Modelo híbrido | 0,063 | 29,57 | 82,9 % | −9,1 % |

El período de prueba se consultó durante el desarrollo, por lo que la evaluación es exploratoria.
