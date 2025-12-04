import mysql.connector

def save_db(image_path, extracted_text, bert, sbert, gpt, textrank, rating):
    # Connect to server
    cnx = mysql.connector.connect(
        host="127.0.0.1",
        port=3306,
        user="root",
        password="Tyrell@(810)",
        database="text_summarization"
    )

    # Get a cursor
    cur = cnx.cursor()
    
    # Use parameterized query to prevent SQL injection
    command = """
    INSERT INTO report (image_path, extract_text, bert, sbert, gpt, rank_text, rating) 
    VALUES (%s, %s, %s, %s, %s, %s, %s)
    """
    values = (image_path, extracted_text, bert, sbert, gpt, textrank, rating)
    
    cur.execute(command, values)
    cnx.commit()


    # Close connection & cursor
    cur.close()
    cnx.close()