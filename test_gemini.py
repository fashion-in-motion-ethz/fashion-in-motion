from google import genai

# Cambiamos la ubicación a la región europea del proyecto
client = genai.Client(
    vertexai=True,
    project="itx-ethcolab-dev",
    location="europe-west4"  # Región europea principal
)

# Probamos con el identificador de modelo estándar en Vertex AI
response = client.models.generate_content(
    model="gemini-1.5-flash-001",
    contents="Responde 'Conexión exitosa' si todo está funcionando correctamente."
)

print(response.text)