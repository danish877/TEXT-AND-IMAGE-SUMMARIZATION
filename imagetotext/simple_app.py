from flask import Flask, request, render_template_string
import os

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'

# Simple HTML template
UPLOAD_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Image Text Extraction</title>
    <style>
        body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
        .container { background: #f5f5f5; padding: 20px; border-radius: 8px; }
        .upload-area { border: 2px dashed #ccc; padding: 40px; text-align: center; margin: 20px 0; }
        .btn { background: #007bff; color: white; padding: 10px 20px; border: none; border-radius: 4px; cursor: pointer; }
        .btn:hover { background: #0056b3; }
        .result { background: white; padding: 20px; margin: 20px 0; border-radius: 4px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🖼️ Image Text Extraction & Summarization</h1>
        <p>Upload an image to extract and summarize text content.</p>
        
        <form method="POST" enctype="multipart/form-data">
            <div class="upload-area">
                <input type="file" name="image" accept="image/*" required>
                <br><br>
                <button type="submit" class="btn">Upload & Process</button>
            </div>
        </form>
        
        {% if message %}
        <div class="result">
            <h3>Result:</h3>
            <p>{{ message }}</p>
        </div>
        {% endif %}
        
        {% if filename %}
        <div class="result">
            <h3>✅ File Uploaded Successfully!</h3>
            <p><strong>Filename:</strong> {{ filename }}</p>
            <p><strong>Status:</strong> Ready for processing</p>
            <p><em>Note: Full text extraction and AI summarization requires additional dependencies.</em></p>
        </div>
        {% endif %}
    </div>
</body>
</html>
'''

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'image' not in request.files:
            return render_template_string(UPLOAD_TEMPLATE, message='No image selected')

        file = request.files['image']
        if file.filename == '':
            return render_template_string(UPLOAD_TEMPLATE, message='No file selected')

        if file:
            # Create upload directory if it doesn't exist
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            
            # Save the file
            image_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(image_path)
            
            return render_template_string(UPLOAD_TEMPLATE, 
                                        filename=file.filename,
                                        message=f'Image saved to: {image_path}')

    return render_template_string(UPLOAD_TEMPLATE)

if __name__ == '__main__':
    app.secret_key = 'simple_demo_key'
    print("🚀 Starting Simple Flask App...")
    print("📱 Open your browser and go to: http://localhost:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)

