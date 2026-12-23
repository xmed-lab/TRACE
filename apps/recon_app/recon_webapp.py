# Flask webapp to launch and monitor infer_recon.py-based
# reconstruction inference.

import argparse
import json
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from datetime import datetime
from flask import Flask, Response, jsonify, redirect, render_template, request, send_file, url_for, stream_with_context, abort

import torch
from torchvision import transforms
from PIL import Image

# Path to infer_recon.py
# from project root
INFER_RECON_SCRIPT = 'infer_recon.py'

# Args sourced from the web form: recon_checkpoint, alignment_checkpoint,
#   device, batch_size, top_k, top_p, cfg_scale
# Args sourced from args.json (written by train_recon.py):
#   eeg_encoder_type, projector, feature_dim,
#   normalize_emb, experiment_mode, test_subject_ids, eeg_data_dir,
#   selected_channels, time_window, image_set_dir, vae_ckpt, var_ckpt, var_depth
# Optional args from args.json: cross_attn_num_heads, use_cross_guidance_per_scale

def create_app(defaults = None):

    # create an app instance
    app = Flask(__name__, template_folder = 'templates', static_folder = 'static')
    app.config['DEFAULTS'] = defaults or {}

    # Global runtime state
    app.runtime = {
        'process' : None,
        'log_queue' : queue.Queue(),
        'tmp_dir' : None,
        'results' : None,
        'start_time' : None,
        'end_time' : None,
        'lock' : threading.Lock(),
        'per_image_metrics' : None,
        # Ground truth image folder
        'gt_images' : None,
        # reader thread
        'reader_thread' : None,
    }

    # Home page with form to configure inference
    @app.route('/', methods = ['GET'])
    def index():
        defaults = app.config['DEFAULTS']
        return render_template('recon_webapp.html', defaults = defaults, runtime = app.runtime)

    # Start inference endpoint
    @app.route('/start', methods = ['POST'])
    def start_inference():

        # only infer once
        with app.runtime['lock']:
            
            # kill previous task if still running
            proc = app.runtime['process']
            if proc is not None:
                try:
                    proc.send_signal(signal.SIGINT)
                    time.sleep(0.5)
                    if proc.poll() is None:
                        proc.kill()
                except Exception:
                    pass
            # kill reader thread if still running
            reader_thread = app.runtime['reader_thread']
            if reader_thread is not None and reader_thread.is_alive():
                # We can't directly kill a thread, but we can signal it to stop by putting a sentinel in the queue
                app.runtime['log_queue'].put(None)  # Sentinel for reader thread to stop
                # Wait briefly for the thread to exit
                reader_thread.join(timeout = 1)
                    
            # reset runtime state (previous inferences only)
            app.runtime['process'] = None
            app.runtime['log_queue'].queue.clear()
            app.runtime['tmp_dir'] = None
            app.runtime['results'] = None
            app.runtime['per_image_metrics'] = { }
            app.runtime['start_time'] = None
            app.runtime['end_time'] = None
            app.runtime['gt_images'] = [] # list of sorted image paths
            app.runtime['reader_thread'] = None

            # Build CLI args for infer_recon.py from form data
            # get form, assume they are there
            form = request.form
            recon_ckpt = form.get('recon_checkpoint', '').strip()
            alignment_ckpt = form.get('alignment_checkpoint', '').strip()
            device = form.get('device', app.config['DEFAULTS'].get('device', 'cuda'))
            batch_size = form.get('batch_size', '16')
            top_k = form.get('top_k', '900')
            top_p = form.get('top_p', '0.95')
            cfg_scale = form.get('cfg_scale', '1.5')
            
            # We must have checkpoints in place
            if recon_ckpt == '' or alignment_ckpt == '':
                return jsonify({'status' : 'error', 'message' : 'recon_checkpoint and alignment_checkpoint are required'}), 400

            # Locate args.json and get necessary args from it
            args_json_path = os.path.join(os.path.dirname(recon_ckpt), '..', 'args.json')
            if not os.path.exists(args_json_path):
                return jsonify({'status' : 'error', 'message' : f'args.json not found at expected location: {args_json_path}'}), 400
            with open(args_json_path, 'r') as f:
                args_json = json.load(f)
            # Required args from args.json
            required_args = [
                'eeg_encoder_type', 'projector', 'feature_dim',
                'normalize_emb', 'experiment_mode',
                'test_subject_ids', 'eeg_data_dir', 'selected_channels', 'time_window',
                'image_set_dir', 'vae_ckpt', 'var_ckpt', 'var_depth',
            ]
            missing_args = [arg for arg in required_args if arg not in args_json]
            if missing_args:
                return jsonify({'status' : 'error', 'message' : f'Missing required args in args.json: {missing_args}'}), 400

            # Create temp output dir for this run
            tmp_dir = tempfile.mkdtemp(prefix = 'recon_')
            app.runtime['tmp_dir'] = tmp_dir

            # collect testing GT images
            gt_testing_images_root = os.path.join(args_json['image_set_dir'], 'test_images')
            if os.path.isdir(gt_testing_images_root):
                # get all classes
                class_folders = sorted(os.listdir(gt_testing_images_root))
                # for each class, get all images
                for class_folder in class_folders:
                    class_path = os.path.join(gt_testing_images_root, class_folder)
                    image_files = sorted([
                        f for f in os.listdir(class_path)
                        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
                    ])
                    for image_file in image_files:
                        app.runtime['gt_images'].append(os.path.join(class_path, image_file))
            else:
                return jsonify({'status' : 'error', 'message' : f'GT testing images folder not found: {gt_testing_images_root}'}), 400

            # Build command
            cmd = [
                sys.executable, '-u', INFER_RECON_SCRIPT,
                '--recon_checkpoint', recon_ckpt,
                '--alignment_checkpoint', alignment_ckpt,
                '--device', device,
                '--batch_size', batch_size,
                '--top_k', top_k,
                '--top_p', top_p,
                '--skip_eval', 'false',
                '--output_dir', tmp_dir,
                '--cfg_scale', cfg_scale,
            ]
            # Add args sourced from args.json
            cmd += [
                '--eeg_encoder_type',      args_json['eeg_encoder_type'],
                '--projector',             args_json['projector'],
                '--feature_dim',           str(args_json['feature_dim']),
                '--normalize_emb',         str(args_json['normalize_emb']),
                '--experiment_mode',       args_json['experiment_mode'],
                '--test_subject_ids',      *map(str, args_json['test_subject_ids']),
                '--eeg_data_dir',          args_json['eeg_data_dir'],
                '--selected_channels',     *map(str, args_json['selected_channels']),
                '--time_window',           *map(str, args_json['time_window']),
                '--image_set_dir',         args_json['image_set_dir'],
                '--vae_ckpt',              args_json['vae_ckpt'],
                '--var_ckpt',              args_json['var_ckpt'],
                '--var_depth',             str(args_json['var_depth']),
            ]
            # Optional cross-attn config
            cross_attn_num_heads = args_json.get('cross_attn_num_heads', '')
            if cross_attn_num_heads:
                cmd += ['--cross_attn_num_heads', str(cross_attn_num_heads)]
            use_cross_guidance = args_json.get('use_cross_guidance_per_scale', '')
            if use_cross_guidance is not None and use_cross_guidance != '':
                cmd += ['--use_cross_guidance_per_scale', str(use_cross_guidance)]

            # Save the run config to tmp folder for record
            with open(os.path.join(tmp_dir, 'run_config.json'), 'w') as f:
                json.dump({'cmd' : cmd, 'form' : dict(form)}, f, indent = 2)

            # Stuff the cmd to the log queue for display
            app.runtime['log_queue'].put(f"Running command:\n{' '.join(cmd)}\n\n")

            # Launch subprocess, capture stdout+stderr
            try:
                proc = subprocess.Popen(
                    cmd, stdout = subprocess.PIPE, stderr = subprocess.STDOUT, bufsize = 1, text = True
                )
            except Exception as e:
                return jsonify({'status' : 'error', 'message' : f'Failed to launch subprocess: {e}'}), 500
            app.runtime['process'] = proc
            # begin thread
            app.runtime['start_time'] = datetime.utcnow().isoformat()

            # Start a thread to read process output and put into queue for SSE
            # streaming
            def reader_thread(proc, log_queue):
                try:
                    # Use an explicit loop instead of the basic iter block
                    while True:
                        line = proc.stdout.readline()
                        # If line is received, push it to the queue
                        if line:
                            log_queue.put(line)
                        # If line is empty and process has finished, terminate the loop
                        if line == '' and proc.poll() is not None:
                            break
                    proc.stdout.close()
                except Exception as e:
                    log_queue.put(f"[ERROR reading process output] {e}\n")
                finally:
                    # Mark termination for SSE stream
                    log_queue.put(None)

            # Daemon thread will exit when main app exits
            # We don't join it since it may be blocked on reading stdout, but
            # that's fine since it will be killed when the main app exits.
            # create thread - output forwarding
            t = threading.Thread(target = reader_thread, args = (proc, app.runtime['log_queue']), daemon = True)
            t.start()
            # save that thread
            app.runtime['reader_thread'] = t

            return jsonify({'status' : 'started', 'tmp_dir' : tmp_dir})

    # SSE logging stream: yields logs as they arrive
    @app.route('/stream')
    def stream_logs():
        # function to generate SSE events
        def event_stream():
            q = app.runtime['log_queue']
            while True:
                try:
                    # get if we still have something (periodically)
                    item = q.get(timeout = 0.1)
                except queue.Empty:
                    # If process finished, allow a finalization check
                    proc = app.runtime['process']
                    if proc is None:
                        time.sleep(0.1)
                        continue
                    if proc.poll() is not None and q.empty():
                        break
                    continue
                if item is None:
                    # Sentinel: process ended
                    break
                # SSE "data:" frame
                # Clean up raw system endings and split by internal newlines safely
                lines = item.replace('\r\n', '\n').replace('\r', '\n').split('\n')
                for line in lines:
                    if line.strip() or line == '': # yield even empty layout spacers
                        yield f"data: {line}\n\n"
            # When process ended, compute results if available
            finalize_postprocess()
            yield "data: [PROCESS ENDED]\n\n"
        return Response(stream_with_context(event_stream()), mimetype = "text/event-stream")

    # Helper: finalize postprocessing after subprocess finished
    # used in stream_logs after process ends
    def finalize_postprocess():
        with app.runtime['lock']:
            proc = app.runtime['process']
            if proc is None:
                return
            # Wait to ensure process finished
            proc.wait(timeout = 1)
            app.runtime['end_time'] = datetime.utcnow().isoformat()

            tmp_dir = app.runtime['tmp_dir']
            results_path = os.path.join(tmp_dir, 'results.json')
            results_img_path = os.path.join(tmp_dir, 'images')
            
            # verify results.json and images folder exist
            if os.path.exists(results_path) and os.path.isdir(results_img_path):
                # Load results.json
                try:
                    with open(results_path, 'r') as f:
                        app.runtime['results'] = json.load(f)
                except Exception as e:
                    app.runtime['results'] = {'error' : f'Failed to load results.json: {e}'}
                # delete the gt images stored by the infer code under tmp/images
                # loop all files, gt images have orig in their names
                for filename in os.listdir(results_img_path):
                    if 'orig' in filename:
                        os.remove(os.path.join(results_img_path, filename))
            else:
                app.runtime['results'] = {'error' : 'results.json or images folder not found in output'}

            # Stop the process (will be invoked when staring next inference or /STOP)

    # Poll status (return current task status)
    @app.route('/status')
    def status():
        proc = app.runtime['process']
        running = proc is not None and proc.poll() is None
        return jsonify({
            'running' : running,
            'tmp_dir' : app.runtime['tmp_dir'],
            'results' : app.runtime['results'],
            'start_time' : app.runtime['start_time'],
            'end_time' : app.runtime['end_time'],
        })

    # List generated images
    # this returns a paired list of paths
    # [(GT, generated), ...]
    @app.route('/images')
    def list_images():
        tmp_dir = app.runtime['tmp_dir']
        images_dir = os.path.join(tmp_dir, 'images')
        gt_images = app.runtime['gt_images']

        if (not os.path.isdir(images_dir)) or (not gt_images):
            return jsonify({'images' : []})

        items = []
        for root, dirs, files in os.walk(images_dir):
            for f in files:
                if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                    items.append(os.path.join(root, f))
        items.sort()

        # assert same lengths
        if len(items) != len(gt_images):
            return jsonify({'images' : []})

        # align GT and generated image paths
        paired = list(zip(gt_images, items))

        return jsonify({'images' : paired})

    # Serve a generated image
    # the client might query about GT or generated image path
    # given by list_images()
    @app.route('/image/<path:filename>')
    def serve_image(filename):
        # Flask removes the leading slash from absolute paths
        # we have to bring it back
        if not filename.startswith('/') and os.path.exists('/' + filename):
            filename = '/' + filename
        # Try convert to absolute path and verify the file exists
        abs_path = os.path.abspath(filename)
        if not os.path.isfile(abs_path):
            abort(404)
        return send_file(abs_path)

    # Return dataset-level metrics
    # all keys in app.runtime['results'] but NOT 'gen_config'
    @app.route('/metrics')
    def get_metrics():
        if app.runtime['results'] is None:
            return jsonify({'status' : 'not_ready'}), 404
        # Filter out 'gen_config' if exists
        metrics = {k : v for k, v in app.runtime['results'].items() if k != 'gen_config'}
        return jsonify({'metrics' : metrics})

    # Return per-image metrics
    # api needs a path pair of the GT / generated image
    # the pair should be one returned in /images endpoint
    @app.route('/per_image_metrics', methods = ['POST'])
    def get_per_image_metrics():
        if app.runtime['results'] is None:
            return jsonify({'status' : 'not_ready'}), 404

        # get the path pair from request body
        data = request.get_json()
        gt_path = data.get('gt_path')
        gen_path = data.get('gen_path')
        # get device for metric computation (optional, default to 'cuda')
        device = data.get('device', app.config['DEFAULTS'].get('device', 'cuda'))
        if not gt_path or not gen_path:
            return jsonify({'status' : 'error', 'message' : 'gt_path and gen_path are required'}), 400

        # Use the path pair as key to look up per-image metrics
        key = f"{gt_path}||{gen_path}"
        per_image_metrics = app.runtime['per_image_metrics'].get(key)
        # Calculate per-image metrics if not already done (lazy evaluation)
        if per_image_metrics is None:
            # make sure gt_path and gen_path are valid
            try:
                gt_abs_path = os.path.abspath(gt_path)
                gen_abs_path = os.path.abspath(gen_path)
            except Exception as e:
                return jsonify({'status' : 'error', 'message' : f'Invalid path: {e}'}), 400
            if not os.path.isfile(gt_abs_path) or not os.path.isfile(gen_abs_path):
                return jsonify({'status' : 'error', 'message' : 'GT or generated image file not found'}), 404
            
            # load two images
            try:
                to_tensor = transforms.Compose([
                transforms.Resize((256, 256),
                                  interpolation = transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                ])
                gt_image = to_tensor(Image.open(gt_abs_path).convert('RGB'))
                gen_image = to_tensor(Image.open(gen_abs_path).convert('RGB'))
                gt_image = torch.stack([gt_image], dim = 0)   # Shape: [1, C, H, W]
                gen_image = torch.stack([gen_image], dim = 0) # Shape: [1, C, H, W]
            except Exception as e:
                return jsonify({'status' : 'error', 'message' : f'Failed to load images: {e}'}), 500

            # compute metrics
            try:
                from eval.evaluate_reconstruction import (
                    compute_pixcorr, compute_ssim, compute_alexnet_metrics,
                    compute_inception_metric, compute_clip_metric,
                    compute_effnet_metric, compute_swav_metric,
                )
                per_image_metrics = { }
                per_image_metrics['PixCorr'] = compute_pixcorr(gt_image, gen_image)
                per_image_metrics['SSIM'] = compute_ssim(gt_image, gen_image)
                per_image_metrics['AlexNet(2)'], \
                per_image_metrics['AlexNet(5)'] = compute_alexnet_metrics(gt_image, gen_image, device, 1)
                per_image_metrics['InceptionV3'] = compute_inception_metric(gt_image, gen_image, device, 1)
                per_image_metrics['CLIP'] = compute_clip_metric(gt_image, gen_image, device, 1)
                per_image_metrics['EffNet-B'] = compute_effnet_metric(gt_image, gen_image, device, 1)
                per_image_metrics['SwAV'] = compute_swav_metric(gt_image, gen_image, device, 1)

            except Exception as e:
                return jsonify({'status' : 'error', 'message' : f'Failed to import evaluation functions: {e}'}), 500
            
            # save to runtime
            app.runtime['per_image_metrics'][key] = per_image_metrics

        # return results
        return jsonify({'metrics' : per_image_metrics})

    # Export results as zip file
    # we create GT/generated-in-ONE images and the results.json
    # the images are in ./images while results.json in zip root
    @app.route('/export')
    def export_results():
        with app.runtime['lock']:
            tmp_dir = app.runtime['tmp_dir']
            results = app.runtime['results']
            gt_images = app.runtime['gt_images']

        if results is None or gt_images is None:
            return jsonify({'status' : 'not_ready'}), 404

        images_dir = os.path.join(tmp_dir, 'images')
        if not os.path.isdir(images_dir):
            return jsonify({'status' : 'not_ready'}), 404

        # create a zip file in memory
        zip_buffer = tempfile.NamedTemporaryFile(delete = False, suffix = '.zip')
        try:
            # Close handle immediately to allow zipfile library exclusive stream control
            zip_buffer.close() 

            with zipfile.ZipFile(zip_buffer.name, 'w') as zip_file:
                # add results.json
                zip_file.writestr('results.json', json.dumps(results, indent = 2))
                # add GT/generated image pairs
                for i, (gt_path, gen_path) in enumerate(zip(gt_images, sorted(os.listdir(images_dir)))):
                    combined_image_name = f"combined_{i}.png"
                    # temp save combined image before adding to zip
                    combined_image_path = os.path.join(tmp_dir, combined_image_name)

                    # create a combined image (side by side)
                    try:
                        gt_image = Image.open(gt_path).convert('RGB')
                        gen_image = Image.open(os.path.join(images_dir, gen_path)).convert('RGB')

                        # resize to same height
                        gt_width, gt_height = gt_image.size
                        gen_width, gen_height = gen_image.size
                        target_height = max(gt_height, gen_height)
                        gt_image = gt_image.resize((int(gt_width * target_height / gt_height), target_height), resample = Image.BILINEAR)
                        gen_image = gen_image.resize((int(gen_width * target_height / gen_height), target_height), resample = Image.BILINEAR)
                        # create combined image
                        combined_width = gt_image.width + gen_image.width
                        combined_image = Image.new('RGB', (combined_width, target_height))
                        combined_image.paste(gt_image, (0, 0))
                        combined_image.paste(gen_image, (gt_image.width, 0))
                        # save combined image to temp path
                        combined_image.save(combined_image_path)
                        # add to zip
                        zip_file.write(combined_image_path, arcname = f"images/{combined_image_name}")
                    except Exception:
                        continue

            # serve the zip file for download
            return send_file(zip_buffer.name, mimetype = 'application/zip', as_attachment = True,
                             download_name = f'recon_results_{datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")}.zip')
        except Exception as e:
            return jsonify({'status' : 'error', 'message' : f'Export initialization failed: {e}'}), 500

    # Stop running inference (best-effort)
    @app.route('/stop', methods = ['POST'])
    def stop():
        with app.runtime['lock']:
            # stop subprocess if still running
            proc = app.runtime['process']
            if proc is None:
                return jsonify({'status' : 'not_running'}), 400
            try:
                proc.send_signal(signal.SIGINT)
                time.sleep(0.5)
                if proc.poll() is None:
                    proc.kill()
            except Exception as e:
                return jsonify({'status' : 'error', 'message' : str(e)}), 500
            
            # stop reader thread if still running
            reader_thread = app.runtime['reader_thread']
            if reader_thread is not None and reader_thread.is_alive():
                # We can't directly kill a thread, but we can signal it to stop by putting a sentinel in the queue
                app.runtime['log_queue'].put(None)  # Sentinel for reader thread to stop
                # Wait briefly for the thread to exit
                reader_thread.join(timeout = 1)

            # reset runtime state (previous inferences only)
            app.runtime['process'] = None
            app.runtime['log_queue'].queue.clear()
            app.runtime['tmp_dir'] = None
            app.runtime['results'] = None
            app.runtime['per_image_metrics'] = { }
            app.runtime['start_time'] = None
            app.runtime['end_time'] = None
            app.runtime['gt_images'] = [] # list of sorted image paths
            app.runtime['reader_thread'] = None

            return jsonify({'status' : 'stopped'})

    return app

def parse_args():
    parser = argparse.ArgumentParser(description = "Run Stage-2 recon webapp")
    parser.add_argument('--recon_checkpoint', type = str, default = '',
                        help = 'Path to recon model checkpoint.')
    parser.add_argument('--alignment_checkpoint', type = str, default = '',
                        help = 'Path to alignment (stage1) checkpoint')
    parser.add_argument('--device', type = str, default = 'cuda',
                        help = 'Device to use by default for infer_recon (script will decide)')
    parser.add_argument('--top_k', type = int, default = 900)
    parser.add_argument('--top_p', type = float, default = 0.95)
    parser.add_argument('--batch_size', type = int, default = 16)
    parser.add_argument('--cfg_scale', type = float, default = 1.5)
    parser.add_argument('--host', type = str, default = '0.0.0.0',
                        help = 'Flask host')
    parser.add_argument('--port', type = int, default = 6480,
                        help = 'Flask port')
    parser.add_argument('--debug', type = str, default = 'false',
                        help = 'Flask debug mode true/false')
    return parser.parse_args()

def main():
    args = parse_args()
    app = create_app(defaults = vars(args))
    debug_mode = args.debug.lower() == 'true'
    # Run Flask app (threaded so background inference process and SSE streaming work)
    print(f"Starting Flask app on {args.host}:{args.port} with debug={debug_mode}")
    app.run(host = args.host, port = args.port, debug = debug_mode)
    print("Flask app has stopped.")

if __name__ == '__main__':
    main()