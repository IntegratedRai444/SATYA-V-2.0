#!/usr/bin/env node

/**
 * SatyaAI Production Failure Testing (JavaScript Version)
 * Tests all critical failure scenarios
 */

const axios = require('axios');
const FormData = require('form-data');

const API_BASE = 'http://localhost:5001/api/v2';

class FailureTester {
  constructor() {
    this.results = [];
  }

  async runAllTests() {
    console.log('🧪 Starting SatyaAI Failure Tests...\n');

    await this.testHealthEndpoint();
    await this.testInvalidFile();
    await this.testLargeFile();
    await this.testMissingAuth();
    await this.testMalformedRequest();

    this.printResults();
    return this.results;
  }

  async testHealthEndpoint() {
    console.log('🔴 Testing: Health Endpoint');
    
    try {
      const response = await axios.get(`${API_BASE}/health/global`);
      
      if (response.status === 200) {
        this.addResult('Health Endpoint', 'PASS', response.data, '', 'Health endpoint responding');
      } else {
        this.addResult('Health Endpoint', 'FAIL', response, 'Expected 200 status', 'Health endpoint not working');
      }
    } catch (error) {
      this.addResult('Health Endpoint', 'FAIL', error, error.message, 'Health endpoint failed');
    }
  }

  async testInvalidFile() {
    console.log('🔴 Testing: Invalid File Type');
    
    try {
      const formData = new FormData();
      formData.append('file', Buffer.from('test'), { filename: 'test.exe', contentType: 'application/octet-stream' });
      
      const response = await axios.post(`${API_BASE}/analyze`, formData, {
        headers: formData.getHeaders(),
        timeout: 5000
      }).catch(err => err.response || err);

      if (response.status === 400 && response.data?.error?.includes('Invalid file type')) {
        this.addResult('Invalid File Type', 'PASS', response.data, '', 'Correctly rejects invalid files');
      } else {
        this.addResult('Invalid File Type', 'FAIL', response, 'Expected 400 for invalid file type', 'Should reject unsupported file types');
      }
    } catch (error) {
      if (error.response?.status === 400) {
        this.addResult('Invalid File Type', 'PASS', error.response.data, '', 'Correctly rejects invalid files');
      } else {
        this.addResult('Invalid File Type', 'FAIL', error, error.message, 'Unexpected error');
      }
    }
  }

  async testLargeFile() {
    console.log('🔴 Testing: Large File Upload');
    
    try {
      // Create a large buffer (over 100MB)
      const largeBuffer = Buffer.alloc(150 * 1024 * 1024); // 150MB
      const formData = new FormData();
      formData.append('file', largeBuffer, { filename: 'large.jpg', contentType: 'image/jpeg' });
      
      const response = await axios.post(`${API_BASE}/analyze`, formData, {
        headers: formData.getHeaders(),
        timeout: 10000,
        maxContentLength: 200 * 1024 * 1024,
        maxBodyLength: 200 * 1024 * 1024
      }).catch(err => err.response || err);

      if (response.status === 413 || (response.data && response.data.error?.includes('too large'))) {
        this.addResult('Large File Upload', 'PASS', response.data, '', 'Correctly rejects oversized files');
      } else {
        this.addResult('Large File Upload', 'FAIL', response, 'Expected 413 for large file', 'Should reject files over size limit');
      }
    } catch (error) {
      if (error.response?.status === 413) {
        this.addResult('Large File Upload', 'PASS', error.response.data, '', 'Correctly rejects oversized files');
      } else {
        this.addResult('Large File Upload', 'FAIL', error, error.message, 'Unexpected error');
      }
    }
  }

  async testMissingAuth() {
    console.log('🔴 Testing: Missing Authentication');
    
    try {
      const formData = new FormData();
      formData.append('file', Buffer.from('test'), { filename: 'test.jpg', contentType: 'image/jpeg' });
      
      const response = await axios.post(`${API_BASE}/analyze`, formData, {
        headers: formData.getHeaders(),
        timeout: 5000
      }).catch(err => err.response || err);

      if (response.status === 401) {
        this.addResult('Missing Auth', 'PASS', response.data, '', 'Correctly requires authentication');
      } else {
        this.addResult('Missing Auth', 'FAIL', response, 'Expected 401 for missing auth', 'Should require valid authentication');
      }
    } catch (error) {
      if (error.response?.status === 401) {
        this.addResult('Missing Auth', 'PASS', error.response.data, '', 'Correctly requires authentication');
      } else {
        this.addResult('Missing Auth', 'FAIL', error, error.message, 'Unexpected error');
      }
    }
  }

  async testMalformedRequest() {
    console.log('🔴 Testing: Malformed Request');
    
    try {
      const response = await axios.post(`${API_BASE}/analyze`, 'invalid data', {
        headers: { 'Content-Type': 'application/json' },
        timeout: 5000
      }).catch(err => err.response || err);

      if (response.status === 400 || response.status === 415) {
        this.addResult('Malformed Request', 'PASS', response.data, '', 'Correctly rejects malformed requests');
      } else {
        this.addResult('Malformed Request', 'FAIL', response, 'Expected 400/415 for malformed request', 'Should reject invalid request formats');
      }
    } catch (error) {
      if (error.response?.status === 400 || error.response?.status === 415) {
        this.addResult('Malformed Request', 'PASS', error.response.data, '', 'Correctly rejects malformed requests');
      } else {
        this.addResult('Malformed Request', 'FAIL', error, error.message, 'Unexpected error');
      }
    }
  }

  addResult(scenario, status, response, error, notes) {
    this.results.push({
      scenario,
      status,
      response,
      error,
      notes
    });
  }

  printResults() {
    console.log('\n📊 FAILURE SCENARIO TEST RESULTS');
    console.log('=====================================\n');

    const passed = this.results.filter(r => r.status === 'PASS').length;
    const failed = this.results.filter(r => r.status === 'FAIL').length;
    const total = this.results.length;

    console.log(`📈 SUMMARY: ${passed}/${total} passed, ${failed} failed\n`);

    this.results.forEach(result => {
      const icon = result.status === 'PASS' ? '✅' : result.status === 'FAIL' ? '❌' : '⚠️';
      console.log(`${icon} ${result.scenario}: ${result.status}`);
      if (result.error) console.log(`   Error: ${result.error}`);
      if (result.notes) console.log(`   Notes: ${result.notes}`);
      console.log('');
    });

    console.log('🎯 PRODUCTION READINESS ASSESSMENT:');
    if (failed === 0) {
      console.log('✅ All critical failure scenarios handled correctly');
      console.log('🚀 SYSTEM IS PRODUCTION READY');
    } else if (failed <= 2) {
      console.log('⚠️ Minor issues found - review and fix before production');
      console.log('🔧 SYSTEM NEEDS MINOR FIXES');
    } else {
      console.log('❌ Multiple failure scenarios not handled properly');
      console.log('🚫 SYSTEM NOT PRODUCTION READY');
    }
  }
}

// Run tests if this file is executed directly
if (require.main === module) {
  const tester = new FailureTester();
  tester.runAllTests().catch(console.error);
}

module.exports = FailureTester;
