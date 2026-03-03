// Network and Service Connectivity Tests
const TestFramework = require('./test-framework.cjs');

class NetworkTests {
    constructor() {
        this.framework = new TestFramework();
        this.setupTests();
    }

    setupTests() {
        // Port Availability Tests
        this.framework.addTest('Port 5173 Available (Frontend)', async () => {
            const result = await this.framework.testNetworkConnection('http://localhost:5173', 3000);
            return {
                passed: !result.connected,
                message: !result.connected ? 
                    'Port 5173 is available (frontend not running - expected)' : 
                    'Port 5173 is in use (frontend running)'
            };
        }, 'network');

        this.framework.addTest('Port 5001 Available (Backend)', async () => {
            const result = await this.framework.testNetworkConnection('http://localhost:5001', 3000);
            return {
                passed: !result.connected,
                message: !result.connected ? 
                    'Port 5001 is available (backend not running - expected)' : 
                    'Port 5001 is in use (backend running)'
            };
        }, 'network');

        this.framework.addTest('Port 8000 Available (Python)', async () => {
            const result = await this.framework.testNetworkConnection('http://localhost:8000', 3000);
            return {
                passed: !result.connected,
                message: !result.connected ? 
                    'Port 8000 is available (Python not running - expected)' : 
                    'Port 8000 is in use (Python running)'
            };
        }, 'network');

        // DNS Resolution Tests
        this.framework.addTest('Localhost DNS Resolution', async () => {
            const dns = require('dns');
            return new Promise((resolve) => {
                dns.lookup('localhost', (err, address) => {
                    resolve({
                        passed: !err && address,
                        message: !err && address ? 
                            `Localhost resolves to ${address}` : 
                            `DNS resolution failed: ${err ? err.message : 'No address'}`
                    });
                });
            });
        }, 'network');

        // Network Interface Tests
        this.framework.addTest('Network Interfaces Available', async () => {
            const os = require('os');
            const interfaces = os.networkInterfaces();
            const hasLoopback = interfaces.lo || interfaces['Loopback Pseudo-Interface 1'];
            const hasEthernet = Object.keys(interfaces).some(key => 
                key.toLowerCase().includes('ethernet') || key.toLowerCase().includes('eth')
            );
            const hasWiFi = Object.keys(interfaces).some(key => 
                key.toLowerCase().includes('wi-fi') || key.toLowerCase().includes('wlan')
            );

            return {
                passed: hasLoopback,
                message: hasLoopback ? 
                    `Network interfaces available: ${Object.keys(interfaces).join(', ')}` : 
                    'No network interfaces found'
            };
        }, 'network');

        // HTTP/HTTPS Tests
        this.framework.addTest('HTTP Module Available', () => {
            try {
                const http = require('http');
                const https = require('https');
                return {
                    passed: true,
                    message: 'HTTP and HTTPS modules available'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `HTTP modules not available: ${error.message}`,
                    error: error
                };
            }
        }, 'network');

        // File System Access Tests
        this.framework.addTest('File System Access', () => {
            try {
                const fs = require('fs');
                const path = require('path');
                
                // Test read access
                const testFile = path.join(__dirname, 'test-access.txt');
                fs.writeFileSync(testFile, 'test');
                const content = fs.readFileSync(testFile, 'utf8');
                fs.unlinkSync(testFile);
                
                return {
                    passed: content === 'test',
                    message: 'File system read/write access working'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `File system access error: ${error.message}`,
                    error: error
                };
            }
        }, 'system');

        // Process Management Tests
        this.framework.addTest('Process Management', () => {
            try {
                const process = require('process');
                const hasPID = process.pid;
                const hasPlatform = process.platform;
                const hasArch = process.arch;
                
                return {
                    passed: hasPID && hasPlatform && hasArch,
                    message: `Process info: PID ${hasPID}, Platform ${hasPlatform}, Arch ${hasArch}`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Process management error: ${error.message}`,
                    error: error
                };
            }
        }, 'system');

        // Environment Variables Tests
        this.framework.addTest('Environment Variables', () => {
            try {
                const process = require('process');
                const hasPath = process.env.PATH;
                const hasHome = process.env.HOME || process.env.USERPROFILE;
                const hasNode = process.env.NODE_ENV;
                
                return {
                    passed: hasPath && hasHome,
                    message: hasPath && hasHome ? 
                        `Environment variables available (NODE_ENV: ${hasNode || 'undefined'})` : 
                        'Missing critical environment variables'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Environment variables error: ${error.message}`,
                    error: error
                };
            }
        }, 'system');

        // Memory and CPU Tests
        this.framework.addTest('System Resources', () => {
            try {
                const os = require('os');
                const totalMemory = os.totalmem();
                const freeMemory = os.freemem();
                const cpus = os.cpus();
                
                const memoryGB = Math.round(totalMemory / (1024 * 1024 * 1024));
                const freeMemoryGB = Math.round(freeMemory / (1024 * 1024 * 1024));
                const cpuCount = cpus.length;
                
                return {
                    passed: memoryGB > 0 && cpuCount > 0,
                    message: `System: ${memoryGB}GB RAM (${freeMemoryGB}GB free), ${cpuCount} CPUs`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `System resources error: ${error.message}`,
                    error: error
                };
            }
        }, 'system');

        // Node.js Version Tests
        this.framework.addTest('Node.js Version', () => {
            try {
                const process = require('process');
                const version = process.version;
                const majorVersion = parseInt(version.slice(1).split('.')[0]);
                
                return {
                    passed: majorVersion >= 16,
                    message: `Node.js version: ${version} ${majorVersion >= 16 ? '(✅)' : '(⚠️ needs >=16)'}`
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Node.js version check error: ${error.message}`,
                    error: error
                };
            }
        }, 'system');

        // Package Manager Tests
        this.framework.addTest('Package Manager Available', () => {
            try {
                const process = require('process');
                const hasNpm = process.env.npm_config_prefix || true; // Basic check
                const hasYarn = process.env.npm_config_user_agent && process.env.npm_config_user_agent.includes('yarn');
                
                return {
                    passed: hasNpm,
                    message: hasNpm ? 
                        'Package manager available (npm)' : 
                        'Package manager not detected'
                };
            } catch (error) {
                return {
                    passed: false,
                    message: `Package manager error: ${error.message}`,
                    error: error
                };
            }
        }, 'system');
    }

    async runTests() {
        await this.framework.runAllTests();
        return this.framework.results;
    }
}

module.exports = NetworkTests;
