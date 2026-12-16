# SPDX-FileCopyrightText: 2026 Kristopher Nolte
# SPDX-License-Identifier: AGPL-3.0-only

"""
Flask web application for ITHILDIN wing analysis.

This module provides a web interface for:
- Uploading wing images for analysis
- Processing images through the ITHILDIN pipeline
- Visualizing predictions and downloading results
- Accessing example data and documentation
- Selecting insect family for analysis (mosquito, drosophila, tsetse)
"""

import json
import os
import tempfile
import shutil
import threading
import time
import uuid
from zipfile import ZipFile

import pandas as pd
from flask import Flask, render_template, request, send_file, session, make_response
from rembg import new_session

import main
import utils
from config_loader import AVAILABLE_FAMILIES

# Initialize background removal session
bgremove_session = new_session()

# Flask app configuration
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
app.config["STATIC_FOLDER"] = "static"
app.config["REQUESTS"] = "static/requests"
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "Apfelkuchen")

# How long (seconds) to keep images of temporary (non-consented) sessions before auto-deletion
TEMP_SESSION_TTL = 600  # 10 minutes

# Set ITHILDIN_TEMP_CLEANUP=0 to never delete images (e.g. when self-hosting)
TEMP_CLEANUP_ENABLED = os.environ.get("ITHILDIN_TEMP_CLEANUP", "1").strip().lower() not in ("0", "false", "no", "off")

# Only these files are removed for non-consented sessions; CSV, TPS and JSON results are always kept
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def delete_session_images(request_dir):
    """
    Delete the image files in a request's processed/ directory, keeping all result files.

    Args:
        request_dir (str): Absolute path to the request_<id> directory

    Returns:
        int: Number of deleted image files
    """
    processed_dir = os.path.join(request_dir, "processed")
    if not os.path.isdir(processed_dir):
        return 0

    deleted = 0
    for entry in os.scandir(processed_dir):
        if entry.is_file() and entry.name.lower().endswith(IMAGE_EXTENSIONS):
            os.remove(entry.path)
            deleted += 1
    return deleted


def _cleanup_expired_sessions():
    """Background thread: delete images of temporary sessions older than TEMP_SESSION_TTL."""
    while True:
        time.sleep(60)  # check every minute
        try:
            base_request_path = os.path.join(BASE_DIR, "static", "requests")
            if not os.path.isdir(base_request_path):
                continue
            now = time.time()
            for entry in os.scandir(base_request_path):
                if not entry.is_dir() or not entry.name.startswith("request_"):
                    continue
                meta_path = os.path.join(entry.path, "meta.json")
                if not os.path.exists(meta_path):
                    continue
                try:
                    with open(meta_path) as f:
                        meta = json.load(f)
                    if not meta.get("allow_storage", True):
                        age = now - meta.get("created_at", now)
                        if age >= TEMP_SESSION_TTL:
                            deleted = delete_session_images(entry.path)
                            if deleted:
                                app.logger.warning(f"Auto-deleted {deleted} images of expired temp session: {entry.name} (results kept)")
                except Exception as e:
                    app.logger.warning(f"Cleanup error for {entry.name}: {e}")
        except Exception as e:
            app.logger.warning(f"Background cleanup error: {e}")


if TEMP_CLEANUP_ENABLED:
    _cleanup_thread = threading.Thread(target=_cleanup_expired_sessions, daemon=True)
    _cleanup_thread.start()
else:
    app.logger.warning("ITHILDIN_TEMP_CLEANUP is disabled: images of non-consented sessions are never deleted")


@app.context_processor
def inject_cleanup_setting():
    """Make the cleanup switch available to all templates."""
    return {"temp_cleanup": TEMP_CLEANUP_ENABLED}


def get_identifier():
    """
    Generate a unique identifier for each user request.

    Returns:
        str: Random 6-character identifier (UUID-based, alphanumeric)
    """
    return str(uuid.uuid4()).replace("-", "")[:6]


@app.route("/search_session", methods=["POST"])
def search_session():
    """
    Search for a previous session by ID and display results.
    
    Returns:
        str: Rendered predictions page HTML if found, or redirect to home with error
    """
    session_id = request.form.get("session_id", "").strip()
    
    if not session_id:
        return render_template("upload.html", 
                             families=list(AVAILABLE_FAMILIES.keys()),
                             error="Please enter a session ID"), 400

    # Validate session_id to only allow safe alphanumeric characters (prevents path traversal)
    if not session_id.isalnum() or len(session_id) > 10:
        return render_template("upload.html",
                             families=list(AVAILABLE_FAMILIES.keys()),
                             error="Invalid session ID format. Please check the ID and try again."), 400
    
    # Build path to potential session
    base_request_path = os.path.join(app.root_path, "static", "requests")
    request_path = os.path.join(base_request_path, f"request_{session_id}")
    csv_file_path = os.path.join(request_path, f"coordinates_{session_id}.csv")
    
    # Check if the session exists
    if not os.path.exists(csv_file_path):
        return render_template("upload.html", 
                             families=list(AVAILABLE_FAMILIES.keys()),
                             error=f"Session ID '{session_id}' not found. Please check the ID and try again."), 404
    
    # Load the CSV file
    try:
        prediction_df = pd.read_csv(csv_file_path, sep=";")
        prediction_dict = prediction_df.to_dict(orient="records")
        
        # Determine family and has_classifier from the data
        # Try to detect from path or use default
        family = "culicidae"  # Default
        has_classifier = True  # Default for culicidae
        
        # Try to detect family from available columns
        if "CNN_Predicted_Taxa" not in prediction_df.columns:
            has_classifier = False
            
        # Update session
        session["identifier"] = session_id
        session["family"] = family
        session["request_path"] = os.path.join(app.config["REQUESTS"], f"request_{session_id}")
        session["request_path_processed"] = os.path.join(session["request_path"], "processed")

        # Read consent from stored metadata if available
        meta_path = os.path.join(request_path, "meta.json")
        allow_storage = True  # default: treat restored sessions as consented
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as mf:
                    allow_storage = json.load(mf).get("allow_storage", True)
            except Exception:
                pass
        session["allow_storage"] = allow_storage

        return render_template(
            "predictions.html", 
            predictions=prediction_dict, 
            request=session_id,
            family=family,
            has_classifier=has_classifier,
            allow_storage=allow_storage,
            num_images=len(prediction_dict)
        )
    except Exception as e:
        app.logger.error(f"Error loading session {session_id}: {e}")
        return render_template("upload.html", 
                             families=list(AVAILABLE_FAMILIES.keys()),
                             error=f"Error loading session: {str(e)}"), 500


@app.route("/")
def start():
    """
    Render the main upload page.

    Returns:
        str: Rendered HTML template for file upload interface
    """
    return render_template("upload.html", families=list(AVAILABLE_FAMILIES.keys()), error=None)


@app.route("/upload_folder", methods=["POST"])
def upload_folder():
    """
    Handle batch upload of wing images and run complete analysis pipeline.

    This endpoint:
    1. Creates a unique request directory for storing results
    2. Processes each uploaded image through ITHILDIN pipeline
    3. Generates landmark predictions using LDA
    4. Saves results to CSV and renders prediction page
    5. Tracks upload and processing time for user feedback

    Returns:
        str: Rendered predictions page HTML, or error message with status code

    Expected form data:
        file: Multiple image files (.jpg, .jpeg, .png, .tif, .tiff)
        family: Selected insect family (culicidae, drosophilidae, glossinidae, psychodidae)
    """
    # Read long-term storage consent (checkbox sends "on" when checked)
    allow_storage = request.form.get("allow_long_term_storage", "off") == "on"
    session["allow_storage"] = allow_storage

    # Get selected family (default to mosquito for backward compatibility)
    selected_family = request.form.get("family", "culicidae")
    
    if selected_family not in AVAILABLE_FAMILIES:
        return "Invalid insect family selection.", 400
    
    # Store family selection in session
    session["family"] = selected_family
    
    # Generate unique identifier for this request
    session["identifier"] = get_identifier()

    # Set up directory structure
    base_request_path = os.path.join(app.root_path, "static", "requests")
    request_id = f"request_{session['identifier']}"
    session["request_path"] = os.path.join(base_request_path, request_id)
    session["request_path_processed"] = os.path.join(
        session["request_path"], "processed"
    )

    # Create directories with error handling
    try:
        os.makedirs(session["request_path"], exist_ok=True)
        os.makedirs(session["request_path_processed"], exist_ok=True)
    except PermissionError as e:
        app.logger.error(f"Permission error: {e}")
        return "Server configuration issue: Unable to create necessary directories.", 500
    except Exception as e:
        app.logger.error(f"Unexpected error: {e}")
        return "An unexpected error occurred.", 500

    # Write metadata for background cleanup
    meta_path = os.path.join(session["request_path"], "meta.json")
    with open(meta_path, "w") as f:
        json.dump({"allow_storage": allow_storage, "created_at": time.time()}, f)

    # Update session paths to use relative URLs
    session["request_path"] = os.path.join(
        app.config["REQUESTS"], f"request_{session['identifier']}"
    )
    session["request_path_processed"] = os.path.join(
        session["request_path"], "processed"
    )

    # Process uploaded files
    files = request.files.getlist("file")
    # Filter for valid image extensions
    allowed_extensions = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    files = [file for file in files if file.filename.endswith(allowed_extensions)]

    # Extract filenames and create output paths
    file_name_list = [file.filename.split(".")[0] for file in files]
    processed_file_name_list = [
        os.path.join(session["request_path_processed"], filename)
        for filename in file_name_list
    ]

    # Run ITHILDIN prediction pipeline on each image with family parameter.
    # Images that fail (e.g. corrupt/unreadable files) are skipped and reported to the user.
    skipped_files = []
    for i, file in enumerate(files):
        image_id = f"{session['identifier']}-{str(i+1).zfill(2)}"
        try:
            main.run_prediction(file, save_path=processed_file_name_list[i], family=selected_family, image_id=image_id, bg_session=bgremove_session)
        except Exception:
            app.logger.exception(f"Skipping {file.filename} in session {session['identifier']} due to processing error")
            skipped_files.append(file.filename)

    num_processed = len(files) - len(skipped_files)
    app.logger.info(f"Processing complete for session {session['identifier']} ({num_processed} images, {len(skipped_files)} skipped)")

    if num_processed == 0:
        error = "No images could be processed."
        if skipped_files:
            error += " Skipped due to a processing error: " + ", ".join(skipped_files)
        return render_template("upload.html", families=list(AVAILABLE_FAMILIES.keys()), error=error), 400

    # Generate dataframe from prediction results
    prediction_df = utils.json_to_dataframe(session["request_path_processed"], semilandmark=True, family=session["family"], with_lm_predictions=False, coordinate_type="unscaled")
    
    # Select relevant columns for output (conditionally include CNN columns)
    has_classifier = AVAILABLE_FAMILIES[selected_family]["has_classification"]

    # Add landmark-based species predictions
    prediction_df, prediction_lm_df, prediction_slm_df = main.get_landmark_predictions(prediction_df, session, has_classifier=has_classifier)

    # Update the main dataframe with the landmark predictions
    prediction_df = utils.json_to_dataframe(session["request_path_processed"], semilandmark=True, family=session["family"], with_lm_predictions=has_classifier, coordinate_type="scaled")

    # Prepare data for download and rendering
    main.prepare_download(prediction_df, prediction_lm_df, prediction_slm_df, has_classifier, session)

    # Prepare data for template
    prediction_dict = prediction_df.to_dict(orient="records")
    title = str(session["identifier"])

    return render_template(
        "predictions.html", 
        predictions=prediction_dict, 
        request=title,
        family=selected_family,
        has_classifier=has_classifier,
        allow_storage=allow_storage,
        num_images=num_processed,
        skipped_files=skipped_files
    )


@app.route("/cleanup_session", methods=["POST"])
def cleanup_session():
    """
    Delete uploaded images for the current session when the user has not
    consented to long-term storage.

    Called automatically via navigator.sendBeacon when the user leaves the
    predictions page.  Only image files inside the ``processed/`` sub-directory
    are removed; CSV / TPS / JSON result files are kept so the user can still
    retrieve them via the session-search feature.

    Returns:
        Response: 204 No Content on success, 400 if session data is missing.
    """
    identifier = session.get("identifier")
    allow_storage = session.get("allow_storage", True)

    if not identifier or identifier == "example":
        return make_response("", 204)

    if not allow_storage and TEMP_CLEANUP_ENABLED:
        request_dir = os.path.join(app.root_path, "static", "requests", f"request_{identifier}")
        deleted = delete_session_images(request_dir)
        if deleted:
            app.logger.warning(f"Deleted {deleted} images of temp session on page leave: request_{identifier} (results kept)")

    return make_response("", 204)


@app.route("/get_example")
def get_example():
    """
    Display example predictions without processing.

    Loads pre-computed example results and displays them in the
    predictions view for demonstration purposes.

    Returns:
        str: Rendered predictions page with example data
    """
    session["identifier"] = "example"
    session["family"] = "culicidae"  

    example_path = os.path.join(
        app.config["STATIC_FOLDER"], "example", "coordinates_example.csv"
    )

    prediction_dict = pd.read_csv(example_path, sep=";").to_dict(orient="records")

    return render_template(
        "predictions.html", 
        predictions=prediction_dict, 
        request="Example",
        family="culicidae",
        has_classifier=True,
        allow_storage=True,
        num_images=len(prediction_dict)
    )


@app.route("/display_pdf")
def display_pdf():
    """
    Serve the mosquito wing removal guide PDF.

    Returns:
        file: PDF file for in-browser display
    """
    pdf_path = os.path.join(
        app.config["STATIC_FOLDER"], "guide", "ConVector_MosquitoWingRemovalGuide.pdf"
    )
    return send_file(pdf_path, as_attachment=False)


@app.route("/display_other_pdf")
def display_other_pdf():
    """
    Serve the species labels guide PDF.

    Returns:
        file: PDF file for in-browser display
    """
    pdf_path = os.path.join(app.config["STATIC_FOLDER"], "guide", "Species.pdf")
    return send_file(pdf_path, as_attachment=False)


@app.route("/download_csv", methods=["GET"])
def download_csv():
    """
    Download predictions as CSV file.

    Returns the predictions CSV for either the current session or
    the example dataset, depending on the session identifier.

    Returns:
        file: CSV file as download attachment
    """
    identifier = session.get("identifier")
    if not identifier:
        return "Session expired or missing. Please upload again.", 400

    if identifier == "example":
        csv_file_path = os.path.join(
            app.config["STATIC_FOLDER"], "example", "coordinates_example.csv"
        )
    else:
        csv_file_path = os.path.join(
            session["request_path"], f"coordinates_{identifier}.csv"
        )
    return send_file(csv_file_path, as_attachment=True)


@app.route("/download_tps", methods=["GET"])
def download_tps():
    """
    Download raw coordinates as TPS file.

    Returns the TPS file for either the current session or
    the example dataset, depending on the session identifier.

    Returns:
        file: TPS file as download attachment
    """
    # Copy tps from analysis folder to request folder for download
    analysis_tps = os.path.join(app.root_path, "analysis", "temp", "input.tps")
    
    identifier = session.get("identifier")
    if not identifier:
        return "Session expired or missing. Please upload again.", 400

    if identifier == "example":
        tps_file_path = os.path.join(
            app.config["STATIC_FOLDER"], "example", "coordinates_example.tps"
        )
    else:
        tps_file_path = os.path.join(
            session["request_path"], f"coordinates_{identifier}_semi.tps"
        )

    shutil.copy(analysis_tps, tps_file_path)

    return send_file(tps_file_path, as_attachment=True)


@app.route("/download_folder", methods=["GET"])
def download_folder():
    """
    Download complete analysis results as ZIP archive.

    Packages all prediction files (JSON, images, CSV) from the session
    into a single ZIP file for download.

    Returns:
        file: ZIP archive containing all analysis results

    Note:
        Temporary ZIP file is automatically cleaned up after sending
    """
    identifier = session.get("identifier")
    if not identifier:
        return "Session expired or missing. Please upload again.", 400

    if identifier == "example":
        folder_path = os.path.join(app.config["STATIC_FOLDER"], "example")
    else:
        folder_path = session["request_path"]

    zip_file_name = f"request_{identifier}.zip"
    zip_path = os.path.join(tempfile.gettempdir(), zip_file_name)

    try:
        with ZipFile(zip_path, "w") as zipObj:
            # Get the root directory name to exclude from the zip archive
            root_dir = os.path.basename(os.path.normpath(folder_path))

            # Iterate over all files in directory tree
            for folderName, subfolders, filenames in os.walk(folder_path):
                for filename in filenames:
                    # Create complete filepath of file
                    filePath = os.path.join(folderName, filename)

                    # Get relative path excluding root directory
                    arcname = os.path.relpath(filePath, folder_path).replace(
                        root_dir + os.sep, "", 1
                    )

                    # Add file to zip with relative path
                    zipObj.write(filePath, arcname=arcname)

        # Send the zipped file
        return send_file(zip_path, as_attachment=True)
    finally:
        # Clean up temporary zip file
        if os.path.exists(zip_path):
            os.remove(zip_path)


if __name__ == "__main__":
    app.run(debug=False)