
from docx import Document

doc = Document()
sections = [
"Portada",
"Agradecimientos",
"Resumen",
"Índice",
"Introducción",
"Problemas a Resolver (priorizados)",
"Objetivos",
"Justificación",
"Marco Teórico (Fundamentos teóricos)",
"Procedimientos y Descripción de las actividades realizadas",
"Resultados (gráficas, prototipos, simulaciones, normativas, etc.)",
"Conclusiones, recomendaciones y experiencia profesional adquirida",
"Competencias desarrolladas y/o aplicadas",
"Fuentes de información"
]

for title in sections:
    doc.add_heading(title, level=1)
    doc.add_paragraph("")

file_path = "/home/felixsn/Escritorio/Proyecto./ProyectoDocument.docx"
doc.save(file_path)

file_path
