// Comprehensive End-to-End Testing Framework
const fs = require('fs');
const path = require('path');

class TestFramework {
    constructor() {
        this.tests = [];
        this.results = {
            passed: 0,
            failed: 0,
            total: 0,
            details: []
        };
        this.projectRoot = 'E:/SATYA-V-2.0';
    }

    addTest(name, testFunction, category = 'general') {
        this.tests.push({ name, testFunction, category });
    }

    async runTest(test) {
        try {
            console.log(`\n🧪 Running: ${test.name} [${test.category}]`);
            const result = await test.testFunction();
            if (result.passed) {
                console.log(`✅ PASSED: ${test.name}`);
                this.results.passed++;
                this.results.details.push({ name: test.name, status: 'PASSED', message: result.message });
            } else {
                console.log(`❌ FAILED: ${test.name} - ${result.message}`);
                this.results.failed++;
                this.results.details.push({ name: test.name, status: 'FAILED', message: result.message, error: result.error });
            }
        } catch (error) {
            console.log(`💥 ERROR: ${test.name} - ${error.message}`);
            this.results.failed++;
            this.results.details.push({ name: test.name, status: 'ERROR', message: error.message, error: error.stack });
        }
        this.results.total++;
    }

    async runAllTests() {
        console.log('🚀 Starting Comprehensive End-to-End Testing Framework');
        console.log('=' .repeat(80));

        for (const test of this.tests) {
            await this.runTest(test);
        }

        this.printSummary();
    }

    printSummary() {
        console.log('\n' + '='.repeat(80));
        console.log('📊 TEST SUMMARY');
        console.log('=' .repeat(80));
        console.log(`Total Tests: ${this.results.total}`);
        console.log(`Passed: ${this.results.passed} ✅`);
        console.log(`Failed: ${this.results.failed} ❌`);
        console.log(`Success Rate: ${((this.results.passed / this.results.total) * 100).toFixed(1)}%`);

        if (this.results.failed > 0) {
            console.log('\n❌ FAILED TESTS:');
            this.results.details.filter(r => r.status === 'FAILED' || r.status === 'ERROR').forEach(test => {
                console.log(`   • ${test.name}: ${test.message}`);
            });
        }

        console.log('\n' + '='.repeat(80));
    }

    fileExists(filePath) {
        return fs.existsSync(path.join(this.projectRoot, filePath));
    }

    readFile(filePath) {
        try {
            return fs.readFileSync(path.join(this.projectRoot, filePath), 'utf8');
        } catch (error) {
            throw new Error(`Cannot read file: ${filePath} - ${error.message}`);
        }
    }

    async testNetworkConnection(url, timeout = 5000) {
        return new Promise((resolve) => {
            const timer = setTimeout(() => {
                resolve({ connected: false, error: 'Timeout' });
            }, timeout);

            const http = require('http');
            const request = http.request(url, { method: 'HEAD', timeout }, (response) => {
                clearTimeout(timer);
                resolve({ connected: true, status: response.statusCode });
            });

            request.on('error', (error) => {
                clearTimeout(timer);
                resolve({ connected: false, error: error.message });
            });

            request.end();
        });
    }
}

module.exports = TestFramework;
