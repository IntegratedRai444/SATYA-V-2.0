import { config } from '../config/environment';
import { getSupabaseClient, testSupabaseConnection, insertTask, getTask, updateTask, deleteTask } from '../lib/supabase';

async function runDatabaseTest() {
  console.log('--------------------------------------------------');
  console.log('📡 SATYA AI - Database & Supabase Health Test');
  console.log('--------------------------------------------------');

  console.log('\n1. Environment Configuration:');
  console.log(`   - SUPABASE_URL: ${config.SUPABASE_URL ? config.SUPABASE_URL.slice(0, 30) + '...' : 'NOT SET'}`);
  console.log(`   - ANON_KEY: ${config.SUPABASE_ANON_KEY ? 'Present' : 'NOT SET'}`);
  console.log(`   - SERVICE_ROLE_KEY: ${config.SUPABASE_SERVICE_ROLE_KEY ? 'Present' : 'NOT SET'}`);

  console.log('\n2. Testing Connectivity:');
  const isConnected = await testSupabaseConnection();
  if (isConnected) {
    console.log('   ✅ Supabase connection test PASSED');
  } else {
    console.log('   ❌ Supabase connection test FAILED');
  }

  const supabase = getSupabaseClient();

  console.log('\n3. Checking Public Database Tables:');
  const tables = ['tasks', 'users', 'audit_logs', 'notifications'];
  for (const table of tables) {
    try {
      const { count, error } = await supabase.from(table).select('*', { count: 'exact', head: true });
      if (error) {
        console.log(`   ⚠️ Table '${table}': ${error.message}`);
      } else {
        console.log(`   ✅ Table '${table}': Accessible (${count ?? 0} records)`);
      }
    } catch (err) {
      console.log(`   ❌ Table '${table}' check error: ${(err as Error).message}`);
    }
  }

  console.log('\n4. Running CRUD Operations on Tasks Table:');
  let testUserId = '00000000-0000-0000-0000-000000000000';
  let createdTaskId: string | null = null;

  try {
    // Create test user via Supabase Auth Admin (satisfies auth.users foreign key constraint)
    try {
      const { data: authData, error: authErr } = await supabase.auth.admin.createUser({
        email: `test_${Date.now()}@satya.ai`,
        password: 'TestPassword123!',
        email_confirm: true
      });
      if (authData?.user?.id) {
        testUserId = authData.user.id;
        console.log(`   ℹ️ Created auth user ID: ${testUserId}`);
      } else {
        console.log(`   ⚠️ Auth user creation error: ${authErr?.message}`);
      }
    } catch (authException) {
      console.log(`   ⚠️ Auth exception: ${(authException as Error).message}`);
    }

    // INSERT
    const created = await insertTask(testUserId, {
      type: 'analysis',
      modality: 'image',
      file_name: 'db_test_sample.jpg',
      file_type: 'image/jpeg',
      file_size: 1024,
      metadata: { test_run: true }
    });
    createdTaskId = created.id;
    if (!createdTaskId) throw new Error('Task creation failed to return ID');
    console.log(`   ✅ INSERT operation successful! Task ID: ${createdTaskId}`);

    // READ
    const fetched = await getTask(createdTaskId);
    console.log(`   ✅ READ operation successful! File: ${fetched.file_name}, Modality: ${fetched.modality}`);

    // UPDATE 1: pending -> processing
    await updateTask(createdTaskId, {
      status: 'processing'
    });

    // UPDATE 2: processing -> completed
    const updated = await updateTask(createdTaskId, {
      status: 'completed',
      result: { status: 'completed', confidence_score: 0.95, prediction: 'real' },
      detection_details: { artifacts_found: false }
    });
    console.log(`   ✅ UPDATE operation successful! Confidence: ${updated.confidence_score}`);

    // DELETE (Soft delete)
    await deleteTask(createdTaskId, testUserId);
    console.log(`   ✅ SOFT DELETE operation successful!`);

    // Clean up created test user
    if (testUserId !== '00000000-0000-0000-0000-000000000000') {
      await supabase.auth.admin.deleteUser(testUserId);
      console.log(`   ✅ Test user cleaned up successfully!`);
    }

  } catch (crudErr) {
    console.log(`   ❌ CRUD test failed: ${(crudErr as Error).message}`);
  }

  console.log('\n--------------------------------------------------');
  console.log('🎉 Database Diagnostic Test Complete!');
  console.log('--------------------------------------------------');
}

runDatabaseTest().catch(console.error);
