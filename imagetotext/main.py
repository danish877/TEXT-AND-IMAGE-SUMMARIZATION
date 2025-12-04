import mysql.connector


cnx = mysql.connector.connect(
    host="127.0.0.1",
    port=3306,
    user="root",
    password="Tyrell@(810)",
    database="text_summarization"
)

# Get a cursor
cur = cnx.cursor()

print("Connected.......................")

# Close connection & cursor
cur.close()
cnx.close()