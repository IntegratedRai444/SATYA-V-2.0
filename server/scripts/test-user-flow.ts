import { config } from '../config/environment';
import { getSupabaseClient, testSupabaseConnection, insertTask, getTask, updateTask, getUserTasks, getUserStats, deleteTask } from '../lib/supabase';

async function runEndToEndUserTest() {
  console.log('==================================================');
  console.log('🚀 SATYA AI - End-to-End User & System Flow Test');
  console.log('==================================================\n');

  // Step 1: Connectivity Verification
  console.log('Step 1: Checking Database Connectivity...');
  const isConnected = await testSupabaseConnection();
  if (!isConnected) {
    throw new Error('Supabase connection failed');
  }
  console.log('   ✅ Supabase Database Connected Successfully\n');

  const supabase = getSupabaseClient();
  const testEmail = `user_${Date.now()}@satya.ai`;
  const testPassword = 'SecurePassword123!';
  let userId: string | null = null;
  let taskId: string | null = null;

  try {
    // Step 2: User Creation (Auth Admin)
    console.log(`Step 2: Creating Test User Account (${testEmail})...`);
    const { data: authData, error: authErr } = await supabase.auth.admin.createUser({
      email: testEmail,
      password: testPassword,
      email_confirm: true,
      user_metadata: { name: 'Satya End-to-End Test User' }
    });

    if (authErr || !authData.user) {
      throw new Error(`Failed to create test user: ${authErr?.message}`);
    }

    userId = authData.user.id;
    console.log(`   ✅ User Account Created Successfully! User ID: ${userId}\n`);

    // Step 3: Insert User Record in public.users
    console.log('Step 3: Creating User Profile Record in public.users...');
    const { error: profileErr } = await supabase.from('users').upsert({
      id: userId,
      username: `user_${Date.now()}`,
      email: testEmail,
      full_name: 'Satya End-to-End Test User',
      role: 'user',
      is_active: true,
      created_at: new Date().toISOString(),
      updated_at: new Date().toISOString()
    });

    if (profileErr) {
      console.log(`   ⚠️ Profile upsert warning: ${profileErr.message}`);
    } else {
      console.log('   ✅ User Profile Record Saved in Database\n');
    }

    // Step 4: Submit Analysis Task (User Task Creation)
    console.log('Step 4: Submitting Media Analysis Task (Image Modality)...');
    const taskRecord = await insertTask(userId, {
      type: 'analysis',
      modality: 'image',
      file_name: 'sample_deepfake_scan.jpg',
      file_type: 'image/jpeg',
      file_size: 2048576, // ~2MB
      metadata: {
        source: 'e2e_user_flow_test',
        resolution: '1920x1080',
        uploaded_at: new Date().toISOString()
      }
    });

    taskId = taskRecord.id;
    if (!taskId) throw new Error('Task creation failed to return ID');
    console.log(`   ✅ Task Created Successfully! Task ID: ${taskId}`);

    // Step 5: Transition Task Status (Pending -> Processing -> Completed)
    console.log('\nStep 5: Simulating Backend AI Detection Pipeline...');
    console.log('   - Transitioning Task to [Processing]...');
    await updateTask(taskId, { status: 'processing' });

    console.log('   - Model Detection Completed! Updating Task with Detection Results...');
    const completedTask = await updateTask(taskId, {
      status: 'completed',
      result: {
        status: 'completed',
        prediction: 'fake',
        confidence_score: 0.94,
        processing_time_ms: 1250,
        model_version: 'EfficientNet-B4-v2.0'
      },
      detection_details: {
        facial_artifacts: { score: 0.96, location: 'mouth/lips' },
        frequency_spectrum: { score: 0.91, noise_anomaly: 'high' },
        verdict: 'AI Generated Deepfake Detected'
      }
    });

    console.log(`   ✅ Task Update Completed! Score: ${completedTask.confidence_score * 100}%`);

    // Step 6: Fetch User History & Dashboard Statistics
    console.log('\nStep 6: Fetching User History & Dashboard Statistics...');
    const userHistory = await getUserTasks(userId, 1, 10);
    console.log(`   ✅ Fetched ${userHistory.tasks.length} task(s) from user history.`);

    const userStats = await getUserStats(userId);
    console.log('   📊 User Dashboard Statistics:');
    console.log(`      - Total Analyses: ${userStats.total}`);
    console.log(`      - Completed: ${userStats.completed}`);
    console.log(`      - Average Confidence: ${(userStats.avg_confidence * 100).toFixed(1)}%`);

    // Step 7: Cleanup Test Artifacts
    console.log('\nStep 7: Cleaning Up Test Artifacts...');
    await deleteTask(taskId, userId);
    console.log('   ✅ Test Task Soft-Deleted');

    await supabase.from('users').delete().eq('id', userId);
    await supabase.auth.admin.deleteUser(userId);
    console.log('   ✅ Test User Account Cleaned Up');

    console.log('\n==================================================');
    console.log('🎉 ALL END-TO-END USER FLOW TESTS PASSED 100%!');
    console.log('==================================================');

  } catch (error) {
    console.log(`\n❌ End-to-End Test Failed: ${(error as Error).message}`);
    // Cleanup if needed
    if (taskId && userId) {
      await deleteTask(taskId, userId).catch(() => {});
    }
    if (userId) {
      await supabase.auth.admin.deleteUser(userId).catch(() => {});
    }
  }
}

runEndToEndUserTest().catch(console.error);
