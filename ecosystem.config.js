module.exports = {
  apps: [
    {
      name: 'satyaai-api',
      script: 'npm start',
      instances: 1,
      exec_mode: 'cluster',
      env: {
        NODE_ENV: 'production',
        PORT: 5001,
      },
      max_memory_restart: '1G',
      watch: false,
      restart_delay: 4000,
      max_restarts: 10,
      error_file: './logs/pm2-error.log',
      out_file: './logs/pm2-out.log',
      log_date_format: 'YYYY-MM-DD HH:mm:ss Z',
    },
    {
      name: 'satyaai-python',
      script: 'server/python/start.sh',
      instances: 1,
      exec_mode: 'fork',
      env: {
        PYTHON_ENV: 'production',
        PORT: 8000,
      },
      max_memory_restart: '2G',
      watch: false,
      restart_delay: 4000,
      max_restarts: 10,
      error_file: './logs/pm2-python-error.log',
      out_file: './logs/pm2-python-out.log',
      log_date_format: 'YYYY-MM-DD HH:mm:ss Z',
    },
  ],
};
